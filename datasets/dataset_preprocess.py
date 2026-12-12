'''
preprocess all rppg datasets: 
    read all rppg signals & videos and save them as hdf5 files (with fps -> 30)
for each .hdf5 file:
    "video_data" : (C, T, H, W), T = 30 / origin_fps * origin_T
    "ecg_data" : (T), T = 30 / origin_ecg_fps * origin_ecg_T
'''

import os
import cv2
import torch
import argparse
import h5py
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tqdm import tqdm
from scipy.io import loadmat

DEFAULT_PREDICTOR = Path(__file__).resolve().parents[1] / 'shape_predictor_68_face_landmarks.dat'


class PreprocessRppgDatasets:
    def __init__(self, args) -> None:
        self.dataset = args.dataset
        self.dataset_dir = args.dataset_dir
        self.output_dir = args.output_dir
        self.landmarks = getattr(args, 'landmarks', 'dlib')
        self.h = args.h
        self.w = args.w
        self.predictor = getattr(args, 'predictor', DEFAULT_PREDICTOR)
        self.workers = getattr(args, 'workers', 1)

    def read_video(self, frame_path, cur_fps, target_fps=30):
        # read video
        cv2.ocl.setUseOpenCL(False)
        cv2.setNumThreads(0)
        video_x = np.empty((len(frame_path), self.h, self.w, 3), dtype=np.float32)
        for i, frame in enumerate(frame_path):
            imageBGR = cv2.imread(frame)
            if imageBGR is None:
                raise ValueError(f'Unreadable cropped frame: {frame}')
            imageRGB = cv2.cvtColor(imageBGR, cv2.COLOR_BGR2RGB)
            video_x[i] = cv2.resize(imageRGB, (self.w, self.h), interpolation=cv2.INTER_CUBIC) # T, H, W, C
        
        # resample when the difference of fps is larger than 1
        target_len = int(len(video_x) * target_fps / cur_fps)
        video_x_torch = torch.from_numpy(video_x.transpose(3, 0, 1, 2)).float().unsqueeze(0).cuda()    # (1, c, T, h, w)
        video_x_torch = torch.nn.functional.interpolate(video_x_torch, size=(target_len, self.h, self.w), mode='trilinear', align_corners=False)
        video_x = video_x_torch.squeeze(0).cpu().numpy().transpose(1, 2, 3, 0) # (T, h, w, c)
        return video_x  # (T, h, w, c)
    
    def resample_ecg(self, ecg, target_len):
        # resample when the difference of fps is larger than 1
        if len(ecg) != target_len:
            ecg_torch = torch.from_numpy(ecg).float().unsqueeze(0).unsqueeze(0)    # (1, T)
            ecg_torch = torch.nn.functional.interpolate(ecg_torch, size=(target_len), mode='linear', align_corners=False)
            ecg = ecg_torch.view(-1).numpy() # (T)
        return ecg

    def preprocess(self):
        if self.dataset == 'PURE':
            self.preprocess_PURE()
        elif self.dataset == 'UBFC':
            self.preprocess_UBFC()
        else:
            raise NotImplementedError

    def preprocess_UBFC(self):
        """Prepare a raw UBFC-rPPG directory or convert a cropped PhysBench archive."""
        if not self.output_dir:
            raise ValueError('--output_dir is required for UBFC')
        output_dir = Path(self.output_dir)
        if Path(self.dataset_dir).is_dir():
            if self.landmarks != 'dlib':
                raise ValueError('Raw UBFC uses the EraserTTA dlib alignment')
            if __package__:
                from .ubfc_raw import preprocess_raw_ubfc
            else:
                from ubfc_raw import preprocess_raw_ubfc
            preprocess_raw_ubfc(Path(self.dataset_dir), output_dir, Path(self.predictor),
                                self.h, self.w, self.workers)
            return
        with h5py.File(self.dataset_dir, 'r') as archive:
            if len(archive) == 0:
                raise ValueError(f'No recordings found in {self.dataset_dir}')
            for name, recording in tqdm(archive.items(), total=len(archive), desc='UBFC'):
                frames = recording['video']
                bvp = recording['bvp'][:]
                times = recording['timestamp'][:]
                if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
                        or bvp.shape != (len(frames),) or times.shape != bvp.shape
                        or len(times) < 2 or not np.isfinite(times).all()
                        or not np.isfinite(bvp).all() or np.any(np.diff(times) <= 0)):
                    raise ValueError(f'Invalid video, BVP or timestamps in UBFC recording {name}')

                times = times - times[0]
                target_times = np.arange(int(times[-1] * 30) + 1) / 30
                frame_positions = np.interp(target_times, times, np.arange(len(times)))
                left_indices = frame_positions.astype(int)
                weights = frame_positions - left_indices
                right_indices = np.minimum(left_indices + 1, len(times) - 1)
                resized = [cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
                           for frame in frames[:]]
                video = np.empty((3, len(target_times), self.h, self.w), dtype=np.uint8)
                for i, (left, right, weight) in enumerate(zip(left_indices, right_indices, weights)):
                    frame = cv2.addWeighted(resized[left], 1 - weight, resized[right], weight, 0)
                    video[:, i] = frame.transpose(2, 0, 1)
                wave = np.interp(target_times, times, bvp).astype(np.float32)

                sample_dir = output_dir / name
                sample_dir.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=sample_dir) as temp_dir:
                    temp_file = Path(temp_dir) / 'sample.hdf5.tmp'
                    with h5py.File(temp_file, 'w') as sample:
                        sample['video_data'] = video
                        sample['ecg_data'] = wave
                    temp_file.replace(sample_dir / 'sample.hdf5')

    def preprocess_PURE(self):
        date_list = [name for name in os.listdir(self.dataset_dir)
                     if (Path(self.dataset_dir) / name / (name + '.json')).is_file()]
        date_list.sort()
        for date in date_list:
            # read video
            pic_type = 'align_crop_pic_fan' if self.landmarks == 'fan' else 'align_crop_pic'
            video_dir = os.path.join(self.dataset_dir, date, pic_type)
            # read label
            json_file = os.path.join(self.dataset_dir, date, date + ".json")
            with open(json_file, 'r') as f:
                data = json.load(f)
            ecg_time_stamp = np.array([i['Timestamp'] for i in data['/FullPackage']])
            ecg = np.array([i['Value']['waveform'] for i in data['/FullPackage']])
            video_time_stamp = np.array([i['Timestamp'] for i in data['/Image']])
            # 基于json文件中的时间戳，保证视频图片文件名的顺序正确
            frame_path = []
            for i in range(len(video_time_stamp)):
                frame_path.append(os.path.join(video_dir, f"Image{video_time_stamp[i]}.png"))

            ecg_time_diffs = np.diff(ecg_time_stamp / 1e9)
            ecg_rate = 1 / ecg_time_diffs.mean()
            frame_time_diffs = np.diff(video_time_stamp / 1e9)
            frame_rate = 1 / frame_time_diffs.mean()

            video_x = self.read_video(frame_path, cur_fps=frame_rate, target_fps=30)
            ecg_signals = self.resample_ecg(ecg, target_len=len(video_x))

            sample = {}
            sample["video_data"] = video_x.transpose(3, 0, 1, 2) # (C, T, H, W)
            sample["ecg_data"] = ecg_signals
            folder = Path(self.output_dir or self.dataset_dir) / date
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=folder) as tmp:
                path = Path(tmp) / 'sample.hdf5'
                with h5py.File(path, 'w') as f:
                    f.attrs['landmarks'] = self.landmarks
                    for key, values in sample.items():
                        f.create_dataset(key, data=values)
                path.replace(folder / 'sample.hdf5')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--dataset', type=str, default='')
    args.add_argument('--dataset_dir', type=str, default='', help='PURE directory, raw UBFC DATASET_2 directory, or PhysBench HDF5 archive')
    args.add_argument('--output_dir', type=str, help='directory for converted recordings (PURE defaults to its input root)')
    args.add_argument('--h', type=int, default=128)
    args.add_argument('--w', type=int, default=128)
    args.add_argument('--landmarks', choices=('fan', 'dlib'), default='dlib', help='crop set for PURE')
    args.add_argument('--predictor', default=DEFAULT_PREDICTOR,
                      help='dlib 68-landmark model for raw UBFC')
    args.add_argument('--workers', type=int, default=1, help='raw UBFC recordings to process in parallel')
    args = args.parse_args()

    preprocess = PreprocessRppgDatasets(args)
    preprocess.preprocess()