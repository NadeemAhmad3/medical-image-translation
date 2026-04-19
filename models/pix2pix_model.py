"""Pix2Pix model for image-to-image translation."""

import torch
from .base_model import BaseModel
from . import networks
from util.util import zero_division
from config.constants import DEFAULT_LAMBDA_L1, DEFAULT_GAMMA_TMSE, ADAM_BETA1, ADAM_BETA2


class Pix2PixModel(BaseModel):
    """Pix2Pix: Conditional GAN for image-to-image translation.
    
    Supports both 2D and 3D image translation with NIfTI medical imaging.
    """

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add Pix2Pix-specific options."""
        parser.set_defaults(norm='batch', netG='unet_256', dataset_mode='aligned')
        parser.add_argument('--lambda_L1', type=float, default=DEFAULT_LAMBDA_L1, 
                           help='L1 loss weight')
        parser.add_argument('--gamma_TMSE', type=float, default=DEFAULT_GAMMA_TMSE,
                           help='Tumor MSE loss weight')
        if is_train:
            parser.set_defaults(pool_size=0, gan_mode='vanilla')
        return parser

    def __init__(self, opt, threed=False):
        """Initialize Pix2Pix model."""
        BaseModel.__init__(self, opt)
        
        self._setup_attributes(opt)
        self._build_networks(opt, threed)
        
        if self.isTrain:
            self._setup_losses(opt)
            self._setup_optimizers(opt)
            self._setup_mixed_precision(opt)
        
        self._setup_data_parallel(opt)

    def _setup_attributes(self, opt):
        """Initialize model attributes."""
        self.mask = None
        self.truth = None
        self.real_A = None
        self.real_B = None
        self.fake_B = None
        self.fp16 = opt.fp16
        self.nifti = opt.dataset_mode == "nifti"
        
        self.loss_names = ['G_GAN', 'G_L1', 'G_L2_T', 'D_real', 'D_fake']
        self.visual_names = ['real_A', 'fake_B', 'real_B', 'truth']
        self.model_names = ['G', 'D'] if self.isTrain else ['G']

    def _build_networks(self, opt, threed):
        """Build generator and discriminator networks."""
        self.netG = networks.define_G(
            opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm,
            not opt.no_dropout, opt.init_type, opt.init_gain,
            self.gpu_ids, opt.upsampling, threed
        )
        
        if self.isTrain:
            self.netD = networks.define_D(
                opt.input_nc + opt.output_nc, opt.ndf, opt.netD,
                opt.n_layers_D, opt.norm, opt.init_type, opt.init_gain,
                self.gpu_ids, threed
            )

    def _setup_losses(self, opt):
        """Initialize loss functions."""
        reduction = "sum" if self.nifti else "mean"
        
        self.criterionGAN = networks.GANLoss(opt.gan_mode).to(self.device)
        self.criterionL1 = torch.nn.L1Loss(reduction=reduction)
        self.criterionTumor = torch.nn.MSELoss(reduction=reduction)

    def _setup_optimizers(self, opt):
        """Initialize optimizers."""
        self.optimizer_G = torch.optim.Adam(
            self.netG.parameters(), lr=opt.lr, betas=(ADAM_BETA1, ADAM_BETA2)
        )
        self.optimizer_D = torch.optim.Adam(
            self.netD.parameters(), lr=opt.lr, betas=(ADAM_BETA1, ADAM_BETA2)
        )
        self.optimizers.extend([self.optimizer_G, self.optimizer_D])

    def _setup_mixed_precision(self, opt):
        """Setup mixed precision training if enabled."""
        if len(opt.gpu_ids) > 0 and self.fp16:
            from apex import amp
            [self.netD, self.netG], [self.optimizer_D, self.optimizer_G] = amp.initialize(
                [self.netD, self.netG],
                [self.optimizer_D, self.optimizer_G],
                opt_level='O1', num_losses=2
            )
            if len(opt.gpu_ids) > 0:
                self.netD = torch.nn.DataParallel(self.netD, opt.gpu_ids)

    def _setup_data_parallel(self, opt):
        """Setup multi-GPU data parallel training."""
        if len(opt.gpu_ids) > 0:
            self.netG = torch.nn.DataParallel(self.netG, opt.gpu_ids)
    def set_input(self, input):
        """Unpack input data from dataloader."""
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        
        # Setup masks
        self.mask = input['mask'] if self.nifti else torch.ones(self.real_B.shape, dtype=torch.bool)
        self.mask = self.mask.to(self.device)
        
        # Setup ground truth
        if self.nifti and input['truth'] is not None:
            self.truth = input['truth']
        else:
            self.truth = torch.zeros(self.real_B.shape, dtype=torch.bool)
        self.truth = self.truth.to(self.device)
        
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        """Generate fake images."""
        self.fake_B = self.netG(self.real_A)

    def backward_D(self):
        """Discriminator backward pass."""
        # Fake images
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)
        
        # Real images
        real_AB = torch.cat((self.real_A, self.real_B), 1)
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)
        
        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        self._backward_with_fp16(self.loss_D, self.optimizer_D, loss_id=0)

    def backward_G(self):
        """Generator backward pass."""
        # Adversarial loss
        fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        
        # L1 loss on masked region
        self.loss_G_L1 = self.criterionL1(
            self.fake_B * self.mask, self.real_B * self.mask
        ) * self.opt.lambda_L1
        self.loss_G_L1 = zero_division(self.loss_G_L1, torch.sum(self.mask))
        
        # Tumor MSE loss
        self.loss_G_L2_T = self.criterionTumor(
            self.fake_B * self.truth, self.real_B * self.truth
        ) * self.opt.gamma_TMSE
        self.loss_G_L2_T = zero_division(self.loss_G_L2_T, torch.sum(self.truth))
        
        # Combined loss
        self.loss_G = self.loss_G_GAN + self.loss_G_L1 + self.loss_G_L2_T
        self._backward_with_fp16(self.loss_G, self.optimizer_G, loss_id=1)

    def _backward_with_fp16(self, loss, optimizer, loss_id):
        """Backward pass with optional mixed precision."""
        if self.fp16:
            from apex import amp
            with amp.scale_loss(loss, optimizer, loss_id=loss_id) as scaled_loss:
                scaled_loss.backward()
        else:
            loss.backward()

    def optimize_parameters(self):
        """Update networks."""
        self.forward()
        
        # Update discriminator
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()
        
        # Update generator
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
