"""Dataset template for custom implementations."""

from data.base_dataset import BaseDataset, get_transform


class TemplateDataset(BaseDataset):
    """Template dataset class."""
    
    @staticmethod
    def modify_commandline_options(parser, is_train):
        """Add dataset-specific options."""
        parser.add_argument('--new_dataset_option', type=float, default=1.0, help='new dataset option')
        parser.set_defaults(max_dataset_size=10, new_dataset_option=2.0)
        return parser

    def __init__(self, opt):
        """Initialize dataset."""
        BaseDataset.__init__(self, opt)
        self.image_paths = []
        self.transform = get_transform(opt)

    def __getitem__(self, index):
        """Return data point and metadata."""
        path = 'temp'
        data_A = None
        data_B = None
        return {'data_A': data_A, 'data_B': data_B, 'path': path}

    def __len__(self):
        """Return total number of images."""
        return len(self.image_paths)
