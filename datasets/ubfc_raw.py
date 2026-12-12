"""Convert read-only UBFC-rPPG DATASET_2 recordings into PhysRAP samples."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import filecmp
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import cv2
import dlib
import h5py
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

if not __package__:  # dataset_preprocess.py invoked by filename
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.util import compute_transform, crop_image, smoothed_face_quads


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open {path}')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def convert_subject(subject, output, predictor_path, h, w):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    video = subject / 'vid.avi'
    labels = subject / 'ground_truth.txt'
    bvp, hr, times = np.loadtxt(labels)
    if (len(times) < 2 or not np.isfinite([bvp, hr, times]).all()
            or np.any(np.diff(times) < 0) or times[-1] <= times[0]):
        raise ValueError(f'Invalid UBFC labels in {labels}')
    # The released preprocessing uses mean frame rate even when timestamps repeat.
    fps = 1 / np.diff(times).mean()
    target_len = int(len(times) * 30 / fps)
    if target_len < 1:
        raise ValueError(f'Invalid resampled length for {subject}')
    destination = output / subject.name
    attrs = {'subject': subject.name, 'landmarks': 'dlib', 'source': str(video),
             'source_mtime_ns': video.stat().st_mtime_ns, 'labels_mtime_ns': labels.stat().st_mtime_ns,
             'predictor': str(predictor_path), 'predictor_mtime_ns': predictor_path.stat().st_mtime_ns,
             'source_frames': len(times), 'fps': 30}
    if destination.is_symlink():
        raise ValueError(f'Refusing symlink output {destination}')
    if destination.exists():
        with h5py.File(destination / 'sample.hdf5', 'r') as sample:
            expected = attrs.copy()
            previous_path = sample.attrs.get('predictor')
            if previous_path and previous_path != str(predictor_path):
                previous = Path(previous_path)
                if (previous.is_file()
                        and previous.stat().st_mtime_ns == sample.attrs.get('predictor_mtime_ns')
                        and filecmp.cmp(previous, predictor_path, shallow=False)):
                    expected.update(predictor=previous_path, predictor_mtime_ns=previous.stat().st_mtime_ns)
            if (all(sample.attrs.get(key) == value for key, value in expected.items())
                    and sample['video_data'].shape == (3, target_len, h, w)
                    and sample['ecg_data'].shape == (target_len,)
                    and len(list((destination / 'align_crop_pic').glob('*.png'))) == len(times)):
                return
        raise ValueError(f'Existing output differs for {subject.name}. Choose a new output directory.')

    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    transforms = (compute_transform(frame, predictor, detector=detector, scale=0.8)
                  for frame in video_frames(video))
    quads = smoothed_face_quads(transforms, center_sigma=1.0, xy_sigma=3.0)
    if quads is None or len(quads) != len(times):
        raise ValueError(f'No usable face or video/label length mismatch in {subject}')

    # Stage outside the loader's search root. Publish crops and HDF5 together.
    with TemporaryDirectory(dir=output.parent, prefix=f'.ubfc-{subject.name}-') as tmp:
        stage = Path(tmp) / subject.name
        crops = stage / 'align_crop_pic'
        crops.mkdir(parents=True)
        frames = np.empty((len(times), h, w, 3), dtype=np.uint8)
        for i, (frame, quad) in enumerate(zip(video_frames(video), quads, strict=True)):
            crop = crop_image(frame, 128, quad.copy())
            crop.save(crops / f'{i:05d}.png', compress_level=1)
            frames[i] = cv2.resize(np.asarray(crop), (w, h), interpolation=cv2.INTER_CUBIC)

        with h5py.File(stage / 'sample.hdf5', 'w') as sample:
            sample.attrs.update(attrs)
            wave = torch.from_numpy(bvp).float().reshape(1, 1, -1)
            sample['ecg_data'] = torch.nn.functional.interpolate(
                wave, size=target_len, mode='linear', align_corners=False).flatten().numpy()
            video_data = sample.create_dataset('video_data', shape=(3, target_len, h, w), dtype='f4')
            for c in range(3):
                channel = torch.from_numpy(frames[..., c]).float()[None, None]
                resized = torch.nn.functional.interpolate(channel, size=(target_len, h, w),
                                                          mode='trilinear', align_corners=False)
                video_data[c] = resized[0, 0].numpy()
        stage.rename(destination)


def preprocess_raw_ubfc(root, output, predictor_path, h, w, workers):
    root, output, predictor_path = root.resolve(), output.resolve(), predictor_path.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('UBFC output must be separate from the raw dataset tree')
    if not predictor_path.is_file():
        raise FileNotFoundError(predictor_path)
    if min(workers, h, w) < 1:
        raise ValueError('Workers and spatial dimensions must be positive')
    subjects = sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r'subject\d+', p.name))
    if not subjects:
        raise ValueError(f'No subject directories in {root}')
    for subject in subjects:
        for name in ('vid.avi', 'ground_truth.txt'):
            if not (subject / name).is_file():
                raise FileNotFoundError(subject / name)
    output.mkdir(parents=True, exist_ok=True)
    convert = partial(convert_subject, output=output, predictor_path=predictor_path, h=h, w=w)
    if workers == 1:
        for subject in tqdm(subjects, desc='UBFC recordings'):
            convert(subject)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in tqdm(pool.map(convert, subjects), total=len(subjects), desc='UBFC recordings'):
                pass
