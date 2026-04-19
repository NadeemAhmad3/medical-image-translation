"""NIfTI dataset loader for 2D/3D MRI image translation."""

from data.base_dataset import BaseDataset, get_params_3d, get_params, get_transform, get_transform_torchio
from config.constants import (SEQUENCE_CHOICES, SMOOTHING_CHOICES, POSTPROCESS_CHOICES,
                               DEFAULT_CHOSEN_SLICE, DEFAULT_SOURCE_SEQUENCE,
                               DEFAULT_TARGET_SEQUENCE, DEFAULT_TRUTH_FOLDER,
                               DEFAULT_SMOOTHING, DEFAULT_POSTPROCESS, DEFAULT_INPUT_NC, DEFAULT_OUTPUT_NC)
import os
from util.util import error, warning, nifti_to_np, np_to_pil, normalize_with_opt
import torchio


class NIfTIDataset(BaseDataset):
    """NIfTI dataset for 2D and 3D MRI image-to-image translation."""

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add dataset-specific options."""
        parser.add_argument('--chosen_slice', type=int, default=DEFAULT_CHOSEN_SLICE, 
                           help='Slice to extract for 2D mode')
        parser.add_argument('--mapping_source', type=str, default=DEFAULT_SOURCE_SEQUENCE, const=DEFAULT_SOURCE_SEQUENCE,
                           nargs='?', choices=SEQUENCE_CHOICES, help='Source MRI sequence')
        parser.add_argument('--mapping_target', type=str, default=DEFAULT_TARGET_SEQUENCE, const=DEFAULT_TARGET_SEQUENCE,
                           nargs='?', choices=SEQUENCE_CHOICES, help='Target MRI sequence')
        parser.add_argument('--excel', action='store_true', help='Export results to CSV')
        parser.add_argument('--smoothing', type=str, default=DEFAULT_SMOOTHING, const=DEFAULT_SMOOTHING, nargs='?',
                           choices=SMOOTHING_CHOICES, help='Smoothing method')
        parser.add_argument('--show_plots', action='store_true', help='Display output plots')
        parser.add_argument('--truth_folder', type=str, default=DEFAULT_TRUTH_FOLDER, 
                           help='Folder containing ground truth labels')
        parser.add_argument('--postprocess', type=int, default=DEFAULT_POSTPROCESS, const=DEFAULT_POSTPROCESS,
                           nargs='?', choices=POSTPROCESS_CHOICES, help='Post-processing method')
        parser.set_defaults(input_nc=DEFAULT_INPUT_NC, output_nc=DEFAULT_OUTPUT_NC)
        return parser


    def __init__(self, opt):
        """Initialize dataset."""
        BaseDataset.__init__(self, opt)
        
        self._setup_paths(opt)
        self._setup_mode(opt)
        self.affine = None
        self.original_shape = None
        self.chosen_slice = opt.chosen_slice

    def _setup_paths(self, opt):
        """Initialize dataset paths."""
        self.image_pathsA = self._load_image_paths(opt.dataroot, opt.phase, opt.mapping_source)
        self.image_pathsB = self._load_image_paths(opt.dataroot, opt.phase, opt.mapping_target)
        self.truthpath = os.path.join(opt.dataroot, opt.phase, opt.truth_folder)
        
        if len(self.image_pathsA) != len(self.image_pathsB):
            error("Source and target images count mismatch")

    def _setup_mode(self, opt):
        """Setup 2D/3D mode based on model."""
        if opt.model == "pix2pix3d":
            self.sliced = False
        elif opt.model == "pix2pix":
            self.sliced = True
        else:
            warning(f"Model {opt.model} not tested, may produce unexpected results")

    @staticmethod
    def _load_image_paths(dataroot, phase, sequence):
        """Load image paths from directory."""
        path = os.path.join(dataroot, phase, sequence)
        files = sorted(os.listdir(path))
        return [os.path.join(path, f) for f in files]


    def __getitem__(self, index):
        """Get dataset item."""
        imgA_path = self.image_pathsA[index]
        imgB_path = self.image_pathsB[index]
        
        if os.path.basename(imgA_path) != os.path.basename(imgB_path):
            error("Image names do not match")
        
        truth_path = os.path.join(self.truthpath, os.path.basename(imgA_path))
        
        if self.sliced:
            return self._get_2d_item(imgA_path, imgB_path, truth_path)
        else:
            return self._get_3d_item(imgA_path, imgB_path, truth_path)

    def _get_2d_item(self, imgA_path, imgB_path, truth_path):
        """Load 2D slice data."""
        A, affine = nifti_to_np(imgA_path, sliced=True, chosen_slice=self.chosen_slice)
        B, affine = nifti_to_np(imgB_path, sliced=True, chosen_slice=self.chosen_slice)
        
        self.original_shape = A.shape
        self.affine = affine
        
        A = normalize_with_opt(A, 0)
        B = normalize_with_opt(B, 0)
        A = np_to_pil(A)
        B = np_to_pil(B)
        
        truth = None
        if os.path.exists(truth_path):
            truth, _ = nifti_to_np(truth_path, sliced=True, chosen_slice=self.chosen_slice)
            truth = (truth != truth.min())
            truth = np_to_pil(truth)
        
        transform_params = get_params(self.opt, A.size)
        c_transform = get_transform(self.opt, transform_params, grayscale=True)
        
        A_torch = c_transform(A)
        B_torch = c_transform(B)
        
        truth_torch = None
        if truth is not None:
            truth_torch = (c_transform(truth).data != c_transform(truth).data.min())
        
        B_mask = (B_torch.data != B_torch.data.min())
        
        return {
            'A': A_torch.data, 'B': B_torch.data,
            'mask': B_mask, 'truth': truth_torch,
            'A_paths': imgA_path, 'B_paths': imgB_path
        }

    def _get_3d_item(self, imgA_path, imgB_path, truth_path):
        """Load 3D volume data."""
        A = torchio.Image(imgA_path, torchio.INTENSITY)
        B = torchio.Image(imgB_path, torchio.INTENSITY)
        
        self.original_shape = A.shape[1:]
        self.affine = A.affine
        
        truth = None
        if os.path.exists(truth_path):
            truth = torchio.LabelMap(truth_path)
            truth.data[truth.data > 1] = 1
        
        transform_params = get_params_3d(self.opt, A.shape)
        c_transform = get_transform_torchio(self.opt, transform_params)
        
        A_torch = c_transform(A)
        B_torch = c_transform(B)
        
        truth_torch = None
        if truth is not None:
            truth_torch = (c_transform(truth).data != c_transform(truth).data.min())
        
        B_mask = (B_torch.data != B_torch.data.min())
        
        return {
            'A': A_torch.data, 'B': B_torch.data,
            'mask': B_mask, 'truth': truth_torch,
            'A_paths': imgA_path, 'B_paths': imgB_path
        }

    def __len__(self):
        """Return the total number of images."""
        return len(self.image_pathsA)
