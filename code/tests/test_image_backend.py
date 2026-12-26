"""No images or CUDA devices are needed for backend selection."""
import unittest
from unittest.mock import call, patch

from loaders.pipelines.loading import LoadMultiViewImageFromMultiSweeps


class TestImageBackend(unittest.TestCase):
    @patch('loaders.pipelines.loading.mmcv.use_backend')
    def test_available(self, use):
        LoadMultiViewImageFromMultiSweeps()
        use.assert_called_once_with('turbojpeg')

    @patch('loaders.pipelines.loading.mmcv.use_backend')
    def test_missing_binding_or_shared_library(self, use):
        for exc in (ImportError, RuntimeError, OSError):
            with self.subTest(error=exc):
                use.reset_mock()
                use.side_effect = [exc('missing decoder'), None]
                LoadMultiViewImageFromMultiSweeps()
                self.assertEqual(use.call_args_list, [call('turbojpeg'), call('cv2')])

    @patch('loaders.pipelines.loading.mmcv.use_backend')
    def test_fallback_errors_are_visible(self, use):
        use.side_effect = [RuntimeError('turbojpeg'), RuntimeError('cv2')]
        with self.assertRaisesRegex(RuntimeError, 'cv2'):
            LoadMultiViewImageFromMultiSweeps()
