"""Base dataset class and transformation utilities."""

import random
import numpy as np
import torch.utils.data as data
from PIL import Image
import torchvision.transforms as transforms
from abc import ABC, abstractmethod
import torchio.transforms as t_transforms


class BaseDataset(data.Dataset, ABC):
    """Abstract base class for datasets."""

    def __init__(self, opt):
        """Initialize dataset with options."""
        self.opt = opt
        self.root = opt.dataroot

    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add dataset-specific options (override in subclass)."""
        return parser

    @abstractmethod
    def __len__(self):
        """Return dataset size."""
        pass

    @abstractmethod
    def __getitem__(self, index):
        """Return data point and metadata."""
        pass


# ============ 2D Image Transformations ============

def get_params(opt, size):
    """Calculate transformation parameters for 2D images."""
    w, h = size
    new_h, new_w = _calculate_new_size_2d(opt, w, h)
    center_pos = _calculate_center(w, h, opt.load_size)
    crop_pos = _calculate_crop_pos_2d(opt, new_w, new_h)
    flip = random.random() > 0.5
    padding = _calculate_padding_2d(opt.load_size, w, h)
    
    return {
        'crop_pos': crop_pos,
        'center_pos': center_pos,
        'padding_vals': padding,
        'flip': flip
    }


def get_transform(opt, params=None, grayscale=False, method=Image.BICUBIC, convert=True):
    """Build 2D image transformation pipeline."""
    transform_list = []
    
    if grayscale:
        transform_list.append(transforms.Grayscale(1))
    
    _add_resize_transforms(transform_list, opt, params, method)
    _add_crop_transforms(transform_list, opt, params)
    _add_flip_transforms(transform_list, opt, params)
    
    if convert:
        _add_normalization(transform_list, grayscale)
    
    return transforms.Compose(transform_list)


# ============ 3D Image Transformations ============

def get_params_3d(opt, size):
    """Calculate transformation parameters for 3D volumes."""
    _, w, h, d = size
    new_h, new_w, new_d = _calculate_new_size_3d(opt, w, h, d)
    crop_pos = _calculate_crop_pos_3d(opt, new_w, new_h, new_d)
    flip = random.random() > 0.5
    
    return {'crop_pos': crop_pos, 'flip': flip}


def get_transform_torchio(opt, params=None, convert=True):
    """Build 3D volume transformation pipeline using TorchIO."""
    transform_list = []
    
    _add_3d_resize_transforms(transform_list, opt, params)
    _add_3d_flip_transforms(transform_list, opt, params)
    
    if convert:
        transform_list.append(t_transforms.RescaleIntensity(out_min_max=(0, 1)))
        transform_list.append(t_transforms.Lambda(lambda img: _normalize_tensor(img, 0.5, 0.5)))
    
    return t_transforms.Compose(transform_list)


# ============ Helper Functions ============

def _calculate_new_size_2d(opt, w, h):
    """Calculate new image dimensions based on preprocessing mode."""
    if opt.preprocess in ['resize_and_crop', 'take_center_and_crop']:
        return opt.load_size, opt.load_size
    elif opt.preprocess == 'scale_width_and_crop':
        return opt.load_size * h // w, opt.load_size
    return h, w


def _calculate_new_size_3d(opt, w, h, d):
    """Calculate new volume dimensions based on preprocessing mode."""
    if opt.preprocess in ['resize_and_crop', 'take_center_and_crop']:
        return opt.load_size, opt.load_size, opt.load_size
    elif opt.preprocess == 'scale_width_and_crop':
        return opt.load_size * h // w, opt.load_size, opt.load_size
    return h, w, d


def _calculate_center(w, h, load_size):
    """Calculate center crop position."""
    return ((w - load_size) // 2, (h - load_size) // 2)


def _calculate_crop_pos_2d(opt, new_w, new_h):
    """Random crop position for 2D."""
    x = random.randint(0, np.maximum(0, new_w - opt.crop_size))
    y = random.randint(0, np.maximum(0, new_h - opt.crop_size))
    return (x, y)


def _calculate_crop_pos_3d(opt, new_w, new_h, new_d):
    """Random crop position for 3D."""
    x = random.randint(0, np.maximum(0, new_w - opt.crop_size))
    y = random.randint(0, np.maximum(0, new_h - opt.crop_size))
    z = random.randint(0, np.maximum(0, new_d - opt.crop_size))
    return (x, y, z)


def _calculate_padding_2d(load_size, w, h):
    """Calculate padding values for 2D image."""
    padding_x = load_size - w
    padding_y = load_size - h
    add_x = padding_x % 2
    add_y = padding_y % 2
    div_x = int(padding_x / 2)
    div_y = int(padding_y / 2)
    return (div_x + add_x, div_y + add_y, div_x, div_y)


def _add_resize_transforms(transform_list, opt, params, method):
    """Add resize transformation based on preprocessing mode."""
    if 'resize' in opt.preprocess:
        transform_list.append(transforms.Resize([opt.load_size, opt.load_size], method))
    elif 'pad' in opt.preprocess:
        transform_list.append(transforms.Pad(params['padding_vals']))
    elif 'scale_width' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: _scale_width(img, opt.load_size, opt.crop_size, method)))
    elif 'take_center' in opt.preprocess:
        transform_list.append(transforms.Lambda(lambda img: _crop_img(img, params['center_pos'], opt.load_size)))


def _add_crop_transforms(transform_list, opt, params):
    """Add crop transformation."""
    if 'crop' in opt.preprocess:
        if params is None:
            transform_list.append(transforms.RandomCrop(opt.crop_size))
        else:
            transform_list.append(transforms.Lambda(lambda img: _crop_img(img, params['crop_pos'], opt.crop_size)))
    elif opt.preprocess == 'none':
        transform_list.append(transforms.Lambda(lambda img: _make_power_2(img, 4, Image.BICUBIC)))


def _add_flip_transforms(transform_list, opt, params):
    """Add flip transformation."""
    if not opt.no_flip:
        if params is None:
            transform_list.append(transforms.RandomHorizontalFlip())
        elif params['flip']:
            transform_list.append(transforms.Lambda(lambda img: _flip_img(img)))


def _add_normalization(transform_list, grayscale):
    """Add normalization to transform list."""
    transform_list.append(transforms.ToTensor())
    if grayscale:
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
    else:
        transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))


def _add_3d_resize_transforms(transform_list, opt, params):
    """Add 3D resize transformations."""
    if opt.preprocess in ['resize', 'pad', 'take_center']:
        transform_list.append(t_transforms.CropOrPad(opt.load_size))
    
    if 'crop' in opt.preprocess and params is not None:
        transform_list.append(t_transforms.Lambda(lambda img: _crop_3d(img, params['crop_pos'], opt.crop_size)))


def _add_3d_flip_transforms(transform_list, opt, params):
    """Add 3D flip transformations."""
    if not opt.no_flip:
        if params is None:
            transform_list.append(t_transforms.RandomFlip(axes=('LR', 'ap')))
        else:
            transform_list.append(t_transforms.RandomFlip(axes=('LR', 'ap'), flip_probability=params['flip']))


# ============ Image Processing Utilities ============

def _normalize_tensor(tensor, mean, std):
    """Normalize tensor."""
    return (tensor - mean) / std


def _make_power_2(img, base, method=Image.BICUBIC):
    """Resize image to power of 2."""
    ow, oh = img.size
    h = int(round(oh / base) * base)
    w = int(round(ow / base) * base)
    if h == oh and w == ow:
        return img
    return img.resize((w, h), method)


def _scale_width(img, target_size, crop_size, method=Image.BICUBIC):
    """Scale image width to target size."""
    ow, oh = img.size
    if ow == target_size and oh >= crop_size:
        return img
    w = target_size
    h = int(max(target_size * oh / ow, crop_size))
    return img.resize((w, h), method)


def _crop_img(img, pos, size):
    """Crop image at position with given size."""
    ow, oh = img.size
    x1, y1 = pos
    tw = th = size
    if ow > tw or oh > th:
        return img.crop((x1, y1, x1 + tw, y1 + th))
    return img


def _crop_3d(img, pos, size):
    """Crop 3D volume at position with given size."""
    _, ow, oh, od = img.shape
    x1, y1, z1 = pos
    tw = th = td = size
    if ow > tw or oh > th or od > td:
        return img[:, x1:x1 + tw, y1:y1 + th, z1:z1 + td]
    return img


def _flip_img(img):
    """Flip image horizontally."""
    return img.transpose(Image.FLIP_LEFT_RIGHT)
