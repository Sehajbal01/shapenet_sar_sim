"""SAR paper figure experiments. `main` runs the full suite via one call."""
import os

# MKL (libiomp5) and PyTorch (libomp) each link their own OpenMP runtime; the
# second to initialize aborts with "OMP: Error #15". Allow the duplicate.
# Must be set before numpy/torch import.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import numpy as np
import PIL
import torch
from matplotlib import pyplot as plt

from config import CONFIG, SHAPENET_CARS_DIR, srn_split_dir
from convert_cvdomes import MODELS_DIR as CVDOMES_MODELS_DIR, cvdomes_ground_raidsa
from render_images import multi_param_sar_experiment, pose_az_el, sar_render_image
from utils import extract_pose_info, generate_pose_mat


# config.json's sar_baseline. Notes on its keys:
#   obj_id/pose_num pin the object and the pose, the sonar baselines' own, so all three modalities
#     image one view. render_random_image draws both at random when None, and also takes
#     azimuth_deg/elevation_deg in place of pose_num. The object may be from any split
#   spatial_bw/spatial_fs, region_radius, num_bounce and asinh_k_ratio match SSS_PAPER_BASELINE
#   wavelength can't be None, unlike the side scan baseline's: strip_map_imaging always demodulates
#     by wavelength, and az_spread_linear_stripmap below needs it
#   waveform 'gaussian', since the default sinc rings; its side lobes streak off the car
#   image_plane_width/height 1.1 frames an srn car the way the side scan images do
#   compression/db_floor/asinh_k_ratio -- the one place these are decided;
#     multi_param_sar_experiment reads these off the baseline (popping them before the rest is
#     forwarded to render_random_image) unless an experiment's overrides set one instead
SAR_PAPER_BASELINE = dict(CONFIG['sar_baseline'])


def _sar_experiments():

    # Synthetic aperture arc length sweep — how azimuth coverage shapes the image.
    az_vals = np.linspace(0, 360, 5).tolist()
    az_spread = dict(
        name='az_spread',
        vary={'azimuth_spread': az_vals},
        overrides={'trajectory_type': 'circular'},  # a linear track can't reach 180 deg
        custom_title_strings=['Azimuth spread: %.0f deg' % a for a in az_vals],
    )

    # Pulse count sweep — how along-track sampling density affects the image.
    pulse_vals = [2 ** k for k in range(3, 11)]  # 8, 16, ..., 1024
    num_pulse = dict(
        name='num_pulse',
        vary={'num_pulse': pulse_vals},
        custom_title_strings=['Pulses: %d' % p for p in pulse_vals],
    )

    # Ray count sweep — how densely the ray grid samples the scene, from half to five times the
    # baseline's rays per side, linearly spaced. Width and height move together, as in the range
    # angle suite's n_ray sweep.
    base_n_ray = SAR_PAPER_BASELINE['n_ray_width']
    n_ray_vals = np.linspace(base_n_ray / 2, 5 * base_n_ray, 5).round().astype(int).tolist()
    n_ray = dict(
        name='n_ray',
        vary={'n_ray_width': n_ray_vals, 'n_ray_height': n_ray_vals},
        custom_title_strings=['Rays: %d x %d' % (r, r) for r in n_ray_vals],
    )

    # Spatial bandwidth sweep — range resolution goes as 1/BW. Fs = 2*BW throughout, as in the
    # baseline, so the panels differ by bandwidth alone and not by how finely each pulse is sampled.
    bwfs_vals = [4, 16, 64, 128, 512]
    fsbw = dict(
        name='fsbw',
        vary={'spatial_bw': bwfs_vals, 'spatial_fs': [2 * bw for bw in bwfs_vals]},
        custom_title_strings=['BW: %d, Fs: %d' % (bw, 2 * bw) for bw in bwfs_vals],
    )

    # The same bandwidth sweep imaged with strip-map instead of the baseline's CBP. strip-map
    # imaging needs a linear track, so the trajectory is pinned to linear here too.
    fsbw_stripmap = dict(
        name='fsbw_stripmap',
        vary={'spatial_bw': bwfs_vals, 'spatial_fs': [2 * bw for bw in bwfs_vals]},
        overrides={'trajectory_type': 'linear', 'imaging_algorithm': 'stripmap'},
        custom_title_strings=['Strip-map, BW: %d, Fs: %d' % (bw, 2 * bw) for bw in bwfs_vals],
    )

    # SNR sweep — sensitivity of the reconstruction to additive receiver noise.
    snr_db_vals = np.linspace(0, 22, 5).tolist()
    snrdb = dict(
        name='snrdb',
        vary={'snr_db': snr_db_vals},
        custom_title_strings=['SNR: %.1f dB' % s for s in snr_db_vals],
    )

    # Noise model comparison — the noise-free image, then two levels each of receiver noise
    # (AWGN on the signal) and speckle (a random surface phase per scatter, see noise.py).
    # A speckle level is its phase spread: 1 is fully developed, 0.75 leaves part of the return coherent.
    noise_types = ['none', 'awgn', 'awgn', 'speckle', 'speckle']
    noise_snr_db = [None, 10.0, 0.0, None, None]
    noise_strengths = [1.0, 0.75, 1.0, 0.75, 1.0]
    noise_model = dict(
        name='noise_model',
        vary={'noise_type': noise_types, 'snr_db': noise_snr_db, 'speckle_strength': noise_strengths},
        custom_title_strings=['No Noise', 'AWGN, SNR: 10 dB', 'AWGN, SNR: 0 dB',
                              'Speckle, Strength: 0.75', 'Speckle, Strength: 1'],
    )

    # Wavelength sweep with magnitude-only CBP — how carrier wavelength shapes the image.
    wavelength_vals = [0.01, 0.05, 0.2, 0.5, 2]
    wavelength = dict(
        name='wavelength',
        vary={'wavelength': wavelength_vals},
        custom_title_strings=['Wavelength: %.2f' % w for w in wavelength_vals],
    )

    # Trajectory geometry comparison — linear (stripmap-like) vs circular (spotlight). Only two
    # trajectory types exist, so the panels pair them at matched angular spreads and close with
    # the full circle, which is the aperture a linear track cannot fly: generate_trajectory
    # asserts a linear spread below 180 deg, since the track runs off to infinity at 180.
    trajectory_types = ['linear', 'circular', 'linear', 'circular', 'circular']
    trajectory_spreads = [45, 45, 135, 135, 360]
    trajectory_type = dict(
        name='trajectory_type',
        vary={'trajectory_type': trajectory_types, 'azimuth_spread': trajectory_spreads},
        custom_title_strings=['%s, %d deg' % (t.capitalize(), a)
                              for t, a in zip(trajectory_types, trajectory_spreads)],
    )

    # Azimuth spread sweep for strip-map imaging on a linear trajectory. Capped at 135 deg
    # (not 180) since generate_trajectory asserts a linear spread strictly below 180 deg, where
    # the track runs off to infinity.
    az_spread_linear_vals = np.linspace(0, 135, 5).tolist()
    az_spread_linear_stripmap = dict(
        name='az_spread_linear_stripmap',
        vary={'azimuth_spread': az_spread_linear_vals},
        overrides={'trajectory_type': 'linear', 'imaging_algorithm': 'stripmap'},
        custom_title_strings=['Linear strip-map, azimuth spread: %.1f deg' % a
                              for a in az_spread_linear_vals],
    )

    # Trajectory noise sweep — how sensor position error along the path degrades the image.
    noise_vals = [0] + (10 ** np.linspace(-4, -2, 4, endpoint=True)).tolist()
    trajectory_noise_var = dict(
        name='trajectory_noise_var',
        vary={'trajectory_noise_var': noise_vals},
        custom_title_strings=['Turbulence: %.2e' % v for v in noise_vals],
    )

    # Transmit-waveform comparison — how the pulse / range-compression window shapes
    # the image. waveform selects the effective range window used inside
    # interpolate_signal: an ideal sinc, a Gaussian pulse, and the matched-filter
    # responses of an LFM chirp and a Barker-13 phase code. Those are four of the five waveforms
    # interpolate_signal implements — the sonar suite's waveform figure covers the fifth, a Hamming
    # window — so the last panel here is the chirp again at twice the bandwidth, the knob that
    # actually sets range resolution once a waveform is chosen. Fs stays at 2*BW as in the
    # baseline, so it follows the wider pulse instead of aliasing it. Twice and not more: past that
    # the range resolution outruns what 64 pulses of aperture resolve in cross range, and the panel
    # turns into grating lobes rather than a sharper car.
    base_bw = SAR_PAPER_BASELINE['spatial_bw']
    waveform_vals = ['sinc', 'gaussian', 'lfm', 'barker13', 'lfm']
    waveform_bw_vals = [base_bw] * 4 + [2 * base_bw]
    waveform = dict(
        name='waveform',
        vary={'waveform': waveform_vals,
              'spatial_bw': waveform_bw_vals,
              'spatial_fs': [2 * bw for bw in waveform_bw_vals]},
        custom_title_strings=['Sinc Interpolation', 'Gaussian Pulse', 'LFM Chirp', 'Barker 13',
                              'LFM Chirp, 2x BW'],
    )

    # sphere
    scale_vals = [1/8, 1/16, 1/32, 1/64, 1/128]
    override_obj_path = os.path.join('/workspace','berian','sphere.obj')
    sphere = dict(
        name='sphere_size',
        vary={'mesh_scale': scale_vals},
        overrides = {'override_obj_path': override_obj_path,
                     # 'debug_gif': True,
                     'make_ground': False,
                     # the paper's fig:sphere-size caption
                     'num_pulse': 256,
                     'azimuth_spread': 90,
                     'compression': 'db',
                    },
        custom_title_strings=['Scale: 1','Scale: 1/2','Scale: 1/4','Scale: 1/8','Scale: 1/16'],
    )

    # CVDomes ground range resolution sweep, one figure per car, at exactly 45 deg elevation where
    # B_s = 1/(ground res * cos(el)). The cars are scaled to 1 l = 5 m (tab:units), about ShapeNet
    # size, so the baseline's ray grid, image plane and region radius frame them as is.
    cvdomes_el = 45
    meters_per_l = 5.0
    cvdomes_unit_m = 4.8 / 12.08  # the Camry .obj is 12.08 units long, 4.8 m as in sec:comparative-analysis
    ground_res_m = [0.1, 0.3048, 0.6096]
    ground_res_labels = ['10 cm', '1 ft', '2 ft']
    ground_res_l = [r / meters_per_l for r in ground_res_m]
    ground_res_bw = [1 / (r * np.cos(np.deg2rad(cvdomes_el))) for r in ground_res_l]
    # the native versions put one pixel per ground resolution cell. CBP's pixel centers are a
    # linspace, so n pixels span n-1 cells; n keeps about the baseline's image plane
    native_px = [round(SAR_PAPER_BASELINE['image_plane_width'] / r) + 1 for r in ground_res_l]
    native_plane = [(n - 1) * r for n, r in zip(native_px, ground_res_l)]
    base_az, _ = pose_az_el(SAR_PAPER_BASELINE['obj_id'], SAR_PAPER_BASELINE['pose_num'])
    cvdomes_ground_res = []
    for car in ('Camry_06212012', 'Tacoma_07092012'):
        car_name = car.split('_')[0]
        bw_vary = {'spatial_bw': ground_res_bw, 'spatial_fs': [2 * bw for bw in ground_res_bw]}
        overrides = {'override_obj_path': os.path.join(CVDOMES_MODELS_DIR, car + '.obj'),
                     'mesh_scale': cvdomes_unit_m / meters_per_l,
                     'object_rotate_xyz': (90.0, 0.0, 90.0),  # as render_cvdomes.py
                     'ground_raidsa': cvdomes_ground_raidsa(),  # the car's own .mp loads with the .obj
                     'pose_num': None,
                     'azimuth_deg': base_az,
                     'elevation_deg': cvdomes_el,
                     'sensor_distance': 1.3,  # the srn pose distance
                     'num_bounce': 3,
                    }
        cvdomes_ground_res.append(dict(
            name='cvdomes_ground_res_%s' % car_name.lower(),
            vary=bw_vary,
            overrides=overrides,
            custom_title_strings=['%s, ground res: %s, BW: %.1f' % (car_name, label, bw)
                                  for label, bw in zip(ground_res_labels, ground_res_bw)],
        ))
        cvdomes_ground_res.append(dict(
            name='cvdomes_ground_res_native_%s' % car_name.lower(),
            vary={**bw_vary,
                  'image_width': native_px, 'image_height': native_px,
                  'image_plane_width': native_plane, 'image_plane_height': native_plane},
            overrides=overrides,
            custom_title_strings=['%s, ground res: %s, %d x %d px' % (car_name, label, n, n)
                                  for label, n in zip(ground_res_labels, native_px)],
        ))

    # Directional lobe exponent sweep, 1 to 100 logarithmically, the same alpha on every triangle
    # of the car and the ground (paper sec:lobe-width)
    alpha_vals = np.logspace(0, 2, 6).tolist()
    lobe_alpha = dict(
        name='lobe_alpha',
        vary={'obj_raidsa': [(*SAR_PAPER_BASELINE['obj_raidsa'][:5], a) for a in alpha_vals],
              'ground_raidsa': [(*SAR_PAPER_BASELINE['ground_raidsa'][:5], a) for a in alpha_vals]},
        custom_title_strings=[r'$\alpha$: %.3g' % a for a in alpha_vals],
    )

    return [
        # az_spread,
        # num_pulse,
        # n_ray,
        # fsbw,
        # fsbw_stripmap,
        # snrdb,
        # noise_model,
        # wavelength,
        # trajectory_type,
        # az_spread_linear_stripmap,
        # trajectory_noise_var,
        # waveform,
        # sphere,
        # *cvdomes_ground_res,
        lobe_alpha,
    ]


SAR_PAPER_EXPERIMENTS = _sar_experiments()


def _normalize_sar_for_display(sar_image, rgb_shape):
    sar_image = sar_image.squeeze(0).detach().cpu().numpy()
    sar_image = np.asarray(sar_image, dtype=np.float32)
    if sar_image.ndim == 2:
        sar_image = np.repeat(sar_image[..., None], 3, axis=2)
    elif sar_image.ndim == 3 and sar_image.shape[2] == 1:
        sar_image = np.repeat(sar_image, 3, axis=2)

    sar_image = np.clip(sar_image, 0.0, None)
    if sar_image.size:
        sar_min = sar_image.min()
        sar_max = sar_image.max()
        if sar_max > sar_min:
            sar_image = (sar_image - sar_min) / (sar_max - sar_min)
        else:
            sar_image = np.zeros_like(sar_image)
    else:
        sar_image = np.zeros_like(sar_image)

    sar_image = (sar_image * 255.0).astype(np.uint8)
    sar_image = cv2.resize(
        sar_image,
        (rgb_shape[1], rgb_shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    return sar_image



def generate_linear_sar_comparison_figure(
    num_examples=4,
    output_path='figures/linear_sar_comparison.png',
    baseline=SAR_PAPER_BASELINE,
    seed=8134,
    min_elevation_deg=20,
):
    """Create a 4-row figure with RGB, spotlight, and strip-map SAR panels."""
    dataset_dir = srn_split_dir('cars_train')
    models_dir = SHAPENET_CARS_DIR

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rng = np.random.RandomState(seed)
    comparison_kwargs = dict(baseline)
    comparison_kwargs['trajectory_type'] = 'linear'

    fig, axes = plt.subplots(num_examples, 3, figsize=(9, 3.2 * num_examples), squeeze=False)

    for row_idx in range(num_examples):
        obj_ids = sorted(os.listdir(dataset_dir))
        obj_id = obj_ids[rng.randint(0, len(obj_ids))]

        pose_dir = os.path.join(dataset_dir, obj_id, 'pose')
        pose_files = sorted(os.listdir(pose_dir))
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Keep drawing random poses until the camera elevation is high enough.
        while True:
            pose_file = pose_files[rng.randint(0, len(pose_files))]
            pose_num = os.path.splitext(pose_file)[0]
            pose_path = os.path.join(pose_dir, pose_file)
            pose = np.loadtxt(pose_path).reshape(1, 4, 4).astype(np.float32)
            target_poses = torch.tensor(pose, device=device)
            elevation_deg = extract_pose_info(target_poses)[5].item()
            if elevation_deg >= min_elevation_deg:
                break

        rgb_path = os.path.join(dataset_dir, obj_id, 'rgb', f'{pose_num}.png')
        mesh_path = os.path.join(models_dir, obj_id, 'models', 'model_normalized.obj')

        rgb = np.array(PIL.Image.open(rgb_path))[..., :3]

        render_kwargs = {
            'spatial_bw': comparison_kwargs['spatial_bw'],
            'spatial_fs': comparison_kwargs['spatial_fs'],
            'waveform': comparison_kwargs['waveform'],
            'snr_db': comparison_kwargs['snr_db'],
            'wavelength': comparison_kwargs['wavelength'],
            'use_sig_magnitude': comparison_kwargs['use_sig_magnitude'],
            'imaging_algorithm': 'cbp',
            'cbp_batch_size': comparison_kwargs['cbp_batch_size'],
            'signal_interpolation': comparison_kwargs['signal_interpolation'],
            'trajectory_type': 'linear',
            'trajectory_noise_var': comparison_kwargs['trajectory_noise_var'],
            'num_bounce': comparison_kwargs['num_bounce'],
            'object_x_flip': comparison_kwargs['object_x_flip'],
            'object_rotate_xyz': comparison_kwargs['object_rotate_xyz'],
            'image_width': comparison_kwargs['image_width'],
            'image_height': comparison_kwargs['image_height'],
            'image_plane_width': comparison_kwargs['image_plane_width'],
            'image_plane_height': comparison_kwargs['image_plane_height'],
            'grid_width': comparison_kwargs['grid_width'],
            'grid_height': comparison_kwargs['grid_height'],
            'n_ray_width': comparison_kwargs['n_ray_width'],
            'n_ray_height': comparison_kwargs['n_ray_height'],
            'region_radius': comparison_kwargs['region_radius'],
            'obj_raidsa': comparison_kwargs['obj_raidsa'],
            'ground_raidsa': comparison_kwargs['ground_raidsa'],
        }

        spotlight = sar_render_image(
            mesh_path,
            comparison_kwargs['num_pulse'],
            target_poses,
            comparison_kwargs['azimuth_spread'],
            **{k: v for k, v in render_kwargs.items() if k != 'imaging_algorithm'},
            imaging_algorithm='cbp',
        )
        stripmap = sar_render_image(
            mesh_path,
            comparison_kwargs['num_pulse'],
            target_poses,
            comparison_kwargs['azimuth_spread'],
            **{k: v for k, v in render_kwargs.items() if k != 'imaging_algorithm'},
            imaging_algorithm='stripmap',
        )

        spotlight_vis = _normalize_sar_for_display(spotlight, rgb.shape)
        stripmap_vis = _normalize_sar_for_display(stripmap, rgb.shape)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].axis('off')

        axes[row_idx, 1].imshow(spotlight_vis, cmap='gray')
        axes[row_idx, 1].axis('off')

        axes[row_idx, 2].imshow(stripmap_vis, cmap='gray')
        axes[row_idx, 2].axis('off')

    fig.subplots_adjust(wspace=0.02, hspace=0.1)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved comparison figure to: {output_path}')
    return output_path


def generate_modality_comparison_figure(
    num_examples=4,
    output_path='figures/modality_comparison.png',
    split='cars_train',
    seed=8134,
):
    """Create a 4-row figure with RGB, CBP SAR, side scan and forward looking sonar panels, rendered as the dataset is."""
    # lazy: generate_dataset imports this module
    import generate_dataset as gd

    modalities = ('cbp_sar', 'side_scan_sonar', 'forward_looking_sonar')
    dataset_dir = srn_split_dir(split)
    obj_ids = sorted(os.listdir(dataset_dir))
    rng = np.random.RandomState(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axes = plt.subplots(num_examples, 1 + len(modalities), figsize=(12, 3.2 * num_examples),
                             squeeze=False)

    for row_idx in range(num_examples):
        obj_id = obj_ids[rng.randint(0, len(obj_ids))]
        object_dir = os.path.join(dataset_dir, obj_id)
        mesh_path = os.path.join(SHAPENET_CARS_DIR, obj_id, 'models', 'model_normalized.obj')

        # one random pose from the dataset's elevation band
        pose_nums, poses, _, _ = gd.plan_object(obj_id, split, True, None, True,
                                                (gd.MIN_ELEVATION_DEG, gd.MAX_ELEVATION_DEG), modalities)
        pose_num = pose_nums[rng.randint(0, len(pose_nums))]
        gd.render_poses(obj_id, object_dir, mesh_path, {pose_num: modalities}, 1, poses,
                        'cuda', False, True, modalities, False)

        rgb = np.array(PIL.Image.open(os.path.join(object_dir, 'rgb', f'{pose_num}.png')))[..., :3]
        panels = [rgb] + [np.array(PIL.Image.open(gd.output_path(object_dir, obj_id, pose_num, m, True)))
                          for m in modalities]
        for col_idx, panel in enumerate(panels):
            axes[row_idx, col_idx].imshow(panel, cmap='gray', vmin=0, vmax=255)
            axes[row_idx, col_idx].axis('off')
        print(f'row {row_idx}: {obj_id} pose {pose_num}, elevation {poses[pose_num][2]:.1f} deg')

    fig.subplots_adjust(wspace=0.02, hspace=0.1)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved comparison figure to: {output_path}')
    return output_path


def run_sar_paper_experiments(experiments=SAR_PAPER_EXPERIMENTS, baseline=SAR_PAPER_BASELINE):
    for exp in experiments:
        kwargs = {**baseline, **exp.get('overrides', {})}
        multi_param_sar_experiment(
            exp['vary'],
            kwargs,
            exp['name'],
            custom_title_strings=exp.get('custom_title_strings'),
        )


if __name__ == '__main__':
    run_sar_paper_experiments()
    # generate_linear_sar_comparison_figure()
