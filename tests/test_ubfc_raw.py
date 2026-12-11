import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
from PIL import Image
import torch

from datasets.ubfc_raw import preprocess_raw_ubfc


class RawUbfcTest(unittest.TestCase):
    def test_reads_raw_subject_and_resumes_complete_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'DATASET_2'
            subject = raw / 'subject11'
            subject.mkdir(parents=True)
            model = Path(tmp) / 'predictor.dat'
            model.touch()
            writer = cv2.VideoWriter(str(subject / 'vid.avi'), cv2.VideoWriter_fourcc(*'MJPG'),
                                     25, (64, 64))
            for i in range(4):
                frame = np.empty((64, 64, 3), dtype=np.uint8)
                frame[:] = (i * 10, 40, 180)
                writer.write(frame)
            writer.release()
            # Duplicate timestamps occur in the shared UBFC recordings.
            rows = [[1, 3, 2, 4], [70] * 4, [2.0, 2.0, 2.1, 2.2]]
            np.savetxt(subject / 'ground_truth.txt', rows)
            original = {p: p.stat().st_mtime_ns for p in subject.iterdir()}
            output = Path(tmp) / 'processed'
            geometry = (np.array([32., 32.]), np.array([15., 0.]), np.array([0., 15.]))
            with (patch('datasets.ubfc_raw.dlib.shape_predictor'),
                  patch('datasets.ubfc_raw.compute_transform',
                        side_effect=[geometry, (None, None, None), geometry, geometry]) as detect):
                preprocess_raw_ubfc(raw, output, model, h=16, w=32, workers=1)
                preprocess_raw_ubfc(raw, output, model, h=16, w=32, workers=1)
                self.assertEqual(detect.call_count, 4)
            self.assertEqual(original, {p: p.stat().st_mtime_ns for p in subject.iterdir()})
            dest = output / subject.name
            crops = sorted((dest / 'align_crop_pic').iterdir())
            self.assertEqual([p.name for p in crops], [f'{i:05d}.png' for i in range(4)])
            with Image.open(crops[0]) as first:
                self.assertEqual(first.size, (128, 128))
                self.assertGreater(first.getpixel((64, 64))[0], 150)  # RGB red channel
            with h5py.File(dest / 'sample.hdf5') as sample:
                length = int(4 * 30 / (1 / np.diff(rows[2]).mean()))
                wave = torch.tensor(rows[0], dtype=torch.float32).reshape(1, 1, 4)
                expected = torch.nn.functional.interpolate(wave, size=length, mode='linear',
                                                           align_corners=False)
                np.testing.assert_allclose(sample['ecg_data'][:], expected.numpy().ravel())
                self.assertEqual(sample['video_data'].shape, (3, length, 16, 32))

    def test_rejects_output_symlink_into_public_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'DATASET_2'
            raw.mkdir()
            alias = Path(tmp) / 'alias'
            alias.symlink_to(raw, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'separate from the raw'):
                preprocess_raw_ubfc(raw, alias / 'output', Path('unused'), 128, 128, 1)
            self.assertEqual(list(raw.iterdir()), [])
