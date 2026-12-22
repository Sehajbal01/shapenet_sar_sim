import sys
import tqdm
import PIL
from PIL import ImageDraw
import imageio
import cv2
import os
from config import SHAPENET_CARS_DIR, srn_split_dir
from utils import get_next_path, generate_pose_mat, savefig, extract_pose_info, plot_image
import torch
import numpy as np
from matplotlib import pyplot as plt

from signal_simulation import interpolate_signal, load_mesh, generate_trajectory
from noise import apply_scatter_noise, apply_signal_noise
from accumulate_scatters import accumulate_scatters

from imaging_algorithms import projected_CBP, strip_map_imaging

from signal_visualization import signal_gif

from paper_figure_layout import panel_display, stitch_panels



def sar_render_image(   file_name, num_pulses, poses, az_spread,
                        spatial_bw = 64,
                        spatial_fs = 64,
                        waveform = 'sinc',
                        debug_gif = False,
                        debug_gif_suffix = None,
                        return_pulses = False,
                        snr_db = None,
                        noise_type = 'awgn',
                        speckle_correlation_length = None,
                        speckle_strength = 1.0,
                        wavelength = None,
                        use_sig_magnitude = True,
                        verbose = False,
                        imaging_algorithm = 'cbp',
                        cbp_batch_size = None,
                        signal_interpolation = 'bilinear',
                        trajectory_type = 'circular',
                        trajectory_noise_var = 0,
                        mesh_scale = None,
                        make_ground = True,
                        num_bounce = 2,
                        object_x_flip = False,
                        object_rotate_xyz = (0.0, 0.0, 0.0),

                        override_obj_path = None,

                        # image size stuff
                        image_width = 64,
                        image_height = 64,
                        image_plane_width = 1,
                        image_plane_height = 1,
                        grid_width = 1,
                        grid_height = 1,
                        n_ray_width = 1,
                        n_ray_height = 1,
                        # range_near = 1,
                        # range_far = 1,
                        region_radius = 1.7,

                        # material properties
                        obj_raidsa =    (1.0, 1.0, 100.0, 0.1, 0.9, 5.0),
                        ground_raidsa = (1.0, 1.0,   1.0, 0.9, 0.1, 5.0),

                        # already-built scene, for a caller rendering many poses of one object
                        preloaded_mesh = None,
                        octree = None,
    ):
    '''
    Render the SAR image(s) of one mesh from a batch of poses.

    inputs:
        imaging_algorithm (str or sequence[str]): 'cbp' or 'stripmap'. Given a sequence, every
            named algorithm is run on the *same* ray trace and signal -- which is everything up
            to the imaging step, and the bulk of the cost -- and a dict keyed by algorithm name
            is returned instead of a single image
        preloaded_mesh (tuple): (mesh, normals, material_properties) as load_mesh returns them,
            used instead of loading file_name. A caller rendering many poses of one object loads
            it once; mesh_scale/make_ground/object_x_flip/object_rotate_xyz/*_raidsa are then that
            caller's business, since the mesh is already built
        octree (Octree): a previously built octree for the mesh, built in the accumulator when
            None. Depends only on the mesh, so it is built once alongside preloaded_mesh
        return_pulses (bool): also return the per-pulse intermediates, as (image, pulses)
        noise_type (str or sequence): 'none', 'awgn', 'speckle', or a list of them; see noise.py.
            awgn is skipped while snr_db is None
        speckle_correlation_length (float): speckle surface patch size, see noise.speckle_phase
        speckle_strength (float): speckle phase spread, 1 = fully developed, see noise.speckle_phase
        remaining arguments: as documented on render_random_image

    outputs:
        sar_image (T,H,W), or {algorithm: (T,H,W)} when imaging_algorithm is a sequence
        pulses (dict): only with return_pulses. trajectory (T,P,3), ranges and energies
            [T][P] of (R',) round-trip scatters, debugging_maps (t,p) -> first-bounce
            {'depth','energy'} (H,W), and the signals (T,P,Z) and sample_z (T,P,Z) imaged
    '''

    # set device
    device = poses.device

    # override the object path if desired
    if override_obj_path is not None:
        print('Overriding object path to %s.'%override_obj_path)
        file_name = override_obj_path

    # load the mesh and hardcode the material properties
    if preloaded_mesh is None:
        mesh, normals, material_properties = load_mesh( file_name,
                                                        device=device,
                                                        make_ground=make_ground,
                                                        scale=mesh_scale,
                                                        obj_raidsa = obj_raidsa,
                                                        ground_raidsa = ground_raidsa,
                                                        x_flip = object_x_flip,
                                                        rotate_xyz = object_rotate_xyz,
                                                    )
    else:
        mesh, normals, material_properties = preloaded_mesh

    # generate the sensor trajectory for each pose
    # (T,P,3)        (T,P,3)              (T,P)
    true_trajectory, perceived_trajectory, cam_azimuth_deg = generate_trajectory(   poses,
                                                        trajectory_type=trajectory_type,
                                                        n_pulses=num_pulses,
                                                        azimuth_spread_deg=az_spread,
                                                        trajectory_noise_var = trajectory_noise_var
                                                    )

    # SAR raytracing / rasterization
    if verbose:
        print('Accumulating scatters...')

    # (T,P,R)   (T,P,R)
    torch.cuda.empty_cache()
    all_ranges, all_energies, debugging_maps, all_positions = accumulate_scatters(
        mesh, normals, material_properties, true_trajectory,
        wavelength     = wavelength,
        debug_gif      = debug_gif or return_pulses,

        # image size stuff
        grid_width     = grid_width,
        grid_height    = grid_height,
        n_ray_width    = n_ray_width,
        n_ray_height   = n_ray_height,

        num_bounce = num_bounce,
        second_bounce_batch_size = 2**9,
        octree = octree,
        return_positions = True,
    )
    all_energies = apply_scatter_noise(all_energies, all_positions, noise_type,
                                       speckle_correlation_length, speckle_strength)
    if verbose:
        print('done.')

    # Generate signal
    # (T,P,Z) (T,P,Z)
    if verbose:
        print('Interpolating signal...')
    T, P = true_trajectory.shape[:2]
    signals_list  = []
    sample_z_list = []
    for t in range(T):
        signals_list.append([])
        sample_z_list.append([])
        for p in range(P):
            sig_tp, sz_tp = interpolate_signal(
                all_ranges[t][p].unsqueeze(0) / 2,   # (1, R') spatial range
                all_energies[t][p].unsqueeze(0),      # (1, R')
                region_radius,
                torch.linalg.norm(true_trajectory[t, p], dim=-1).reshape(1),  # (1,)
                spatial_bw = spatial_bw, spatial_fs = spatial_fs,
                waveform = waveform,
                batch_size = None,
            )
            signals_list[t].append(sig_tp.squeeze(0))    # (Z,)
            sample_z_list[t].append(sz_tp.squeeze(0))    # (Z,)
    signals  = torch.stack([torch.stack(row) for row in signals_list])   # (T,P,Z)
    sample_z = torch.stack([torch.stack(row) for row in sample_z_list])  # (T,P,Z)
    if verbose:
        print('done.')

    # receiver noise
    signals = apply_signal_noise(signals, noise_type, snr_db)

    # convert to signal magnitude if desired
    complex_signals = signals
    if use_sig_magnitude:
        signals = signals.abs()

    # Compute sar image. Every algorithm images the one signal built above, so asking for
    # several costs only the imaging steps and not another ray trace
    one_algorithm = isinstance(imaging_algorithm, str)
    algorithms = (imaging_algorithm,) if one_algorithm else tuple(imaging_algorithm)
    sar_images = {}
    for algorithm in algorithms:
        if verbose:
            print('Computing SAR image (%s)...'%algorithm)
        if algorithm == 'cbp':
            sar_images[algorithm] = projected_CBP(
                signals,
                sample_z,
                perceived_trajectory,
                spatial_fs,
                image_plane_rotation_deg = cam_azimuth_deg+90,
                image_width = image_width,
                image_height = image_height,
                image_plane_width = image_plane_width,
                image_plane_height = image_plane_height,
                batch_size = cbp_batch_size,
                signal_interpolation = signal_interpolation,
                coherent_integration = not use_sig_magnitude,
                wavelength = wavelength,
            )
        elif algorithm == 'stripmap':
            sar_images[algorithm] = strip_map_imaging(
                complex_signals,
                wavelength,
                perceived_trajectory,
                sample_z,
                spatial_fs,
                planar_wave = True,
                image_plane_rotation_deg = cam_azimuth_deg+90,
                image_width = image_width,
                image_height = image_height,
                image_plane_width = image_plane_width,
                image_plane_height = image_plane_height,
                batch_size = cbp_batch_size,
                signal_interpolation = signal_interpolation,
            )
        else:
            raise ValueError('Invalid imaging algorithm \'%s\', expected \'cbp\' or \'stripmap\''%algorithm)
        if verbose:
            print('done.')

    # # save the sar image with colorbar for qualitative analysis
    # plot_image(sar_image, title="SAR", cmap='inferno', db=True)
    # savefig(get_next_path("figures/colorbar_sar_image.png"))

    # make a gif if desired
    if debug_gif:
        signal_gif(signals, sample_z, debugging_maps, all_ranges, all_energies, region_radius, suffix=debug_gif_suffix)

    # a caller that named one algorithm as a string gets that one image back, as before
    image = sar_images[imaging_algorithm] if one_algorithm else sar_images
    if return_pulses:
        return image, dict(trajectory=true_trajectory, ranges=all_ranges, energies=all_energies,
                           debugging_maps=debugging_maps, signals=signals, sample_z=sample_z)
    return image




def _find_split_dir(obj_id):
    '''The srn_cars split directory holding obj_id, so an object from any split can be named.'''
    for split in ('cars_train', 'cars_val', 'cars_test'):
        if os.path.isdir(os.path.join(srn_split_dir(split), obj_id)):
            return srn_split_dir(split)
    raise FileNotFoundError('object %s is in none of the srn_cars splits' % obj_id)


def pose_az_el(obj_id, pose_num):
    '''Azimuth and elevation in deg of one srn_cars pose, from any split.'''
    pose_path = os.path.join(_find_split_dir(obj_id), obj_id, 'pose', '%s.txt' % pose_num)
    pose = np.loadtxt(pose_path).reshape(1, 4, 4).astype(np.float32)
    pose_info = extract_pose_info(torch.from_numpy(pose))
    return pose_info[6].item(), pose_info[5].item()


def _nearest_pose_num(dataset_dir, obj_id, azimuth_deg, elevation_deg):
    '''
    The pose of obj_id whose look direction is closest to (azimuth_deg, elevation_deg), so an image
    can be pinned by the az/el that generate_dataset.py's gifs stamp on their frames, and still be
    rendered from the pose file itself -- the same pose, and the same rgb, the dataset used.

    outputs:
        pose_num (str), and that pose's azimuth and elevation in deg
    '''
    def look(az, el):
        az, el = np.deg2rad(az), np.deg2rad(el)
        return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    target = look(azimuth_deg, elevation_deg)
    pose_dir = os.path.join(dataset_dir, obj_id, 'pose')
    best = None
    for f in sorted(os.listdir(pose_dir)):
        pose = np.loadtxt(os.path.join(pose_dir, f)).reshape(1, 4, 4).astype(np.float32)
        pose_info = extract_pose_info(torch.from_numpy(pose))
        az, el = pose_info[6].item(), pose_info[5].item()
        cos_angle = float(np.dot(look(az, el), target))
        if best is None or cos_angle > best[0]:
            best = (cos_angle, os.path.splitext(f)[0], az, el)
    return best[1:]


def render_random_image(
        obj_id = None,
        pose_num = None,
        azimuth_deg = None,
        elevation_deg = None,
        sensor_distance = None,
        debug_gif = False,
        num_pulse = 120,
        azimuth_spread = 180,
        spatial_fs = 64,
        spatial_bw = 64,
        waveform = 'sinc',
        snr_db = None,
        noise_type = 'awgn',
        speckle_correlation_length = None,
        speckle_strength = 1.0,
        wavelength = None,
        use_sig_magnitude=True,
        suffix = None,
        imaging_algorithm = 'cbp',
        cbp_batch_size = None,
        signal_interpolation = 'bilinear',
        trajectory_type = 'circular',
        trajectory_noise_var = 0,
        mesh_scale = None,
        make_ground = True,
        num_bounce = 2,
        object_x_flip = False,
        object_rotate_xyz = (0.0, 0.0, 0.0),

        override_obj_path = None,

        image_plane_width = 1,
        image_plane_height = 1,
        image_width = 64,
        image_height = 64,
        grid_width = 1,
        grid_height = 1,
        n_ray_width = 1,
        n_ray_height = 1,
        # range_near = 1,
        # range_far = 1,
        region_radius = 1.7,

        # material properties
        obj_raidsa =    (1.0, 1.0, 100.0, 0.1, 0.9, 5.0),
        ground_raidsa = (1.0, 1.0,   1.0, 0.9, 0.1, 5.0),

        log_scale = False,
    ):
    """
    Renders an image from the ShapeNet dataset using SAR simulation.

    inputs:
        obj_id (str): srn_cars object id, from any split; a random cars_train one is drawn when None
        pose_num (str): pose/rgb file stem for that object; a random one is drawn when None
        azimuth_deg, elevation_deg (float): instead of pose_num, pick the object's pose nearest
            this look direction. Both or neither, and not together with pose_num
        sensor_distance (float): with azimuth_deg/elevation_deg, render from exactly that look at this
            distance instead of the nearest pose; the rgb is still the nearest pose's
        remaining arguments: as in sar_render_image
    """

    # dataset locations come from config.json. A named object is looked up in whichever split has
    # it, since generate_dataset.py's test run renders cars_test
    dataset_dir = srn_split_dir('cars_train') if obj_id is None else _find_split_dir(obj_id)
    models_dir = SHAPENET_CARS_DIR

    if (azimuth_deg is None) != (elevation_deg is None):
        raise ValueError('give both azimuth_deg and elevation_deg, or neither')
    if azimuth_deg is not None and pose_num is not None:
        raise ValueError('give pose_num or azimuth_deg/elevation_deg, not both')
    if sensor_distance is not None and azimuth_deg is None:
        raise ValueError('sensor_distance needs azimuth_deg/elevation_deg')

    # left None, both are drawn at random in this order, so a caller that seeds np.random still
    # gets the pick it used to
    if obj_id is None:
        all_obj_id = os.listdir(dataset_dir)  # list all object IDs in the dataset
        obj_id     = np.random.choice(all_obj_id, 1)[0]  # randomly select an object ID from the dataset
    print('Selected object ID: ', obj_id)

    if azimuth_deg is not None:
        pose_num, az, el = _nearest_pose_num(dataset_dir, obj_id, azimuth_deg, elevation_deg)
        print('Nearest pose to az %.1f el %.1f: %s (az %.1f el %.1f)'
              % (azimuth_deg, elevation_deg, pose_num, az, el))

    if pose_num is None:
        all_pose_paths = os.path.join(dataset_dir,obj_id,'pose')
        all_pose_nums  = os.listdir(all_pose_paths)
        pose_num       = np.random.choice(all_pose_nums, 1)[0].split('.')[0]
    print('Selected pose number: ', pose_num)

    if suffix is None:
        suffix = '%s_%s'%(pose_num, obj_id)

    # load image, pose, and mesh
    rgb_path  = os.path.join(dataset_dir, obj_id, 'rgb', '%s.png'%pose_num)
    pose_path = os.path.join(dataset_dir, obj_id, 'pose', '%s.txt'%pose_num)
    mesh_path = os.path.join(models_dir, obj_id, 'models', 'model_normalized.obj')
    rgb  = np.array(PIL.Image.open(rgb_path))[...,:3] # (H, W, 3)
    pose = np.loadtxt(pose_path).reshape(1,4,4).astype(np.float32)  # (4, 4)
    if sensor_distance is not None:
        pose = generate_pose_mat(azimuth_deg, elevation_deg, sensor_distance).reshape(1,4,4).numpy()

    # print the center azimuth and elevation for the selected pose
    pose_info = extract_pose_info(torch.tensor(pose))
    center_az, center_el = pose_info[6].item(), pose_info[5].item()
    print('Center azimuth (deg):   ', center_az)
    print('Center elevation (deg): ', center_el)

    # get azimuth, elevation, and distance from the pose
    target_poses = torch.tensor(pose, device='cuda') # (1, 4, 4)
    # target_poses = generate_pose_mat(0,90,1.3, device='cuda').reshape(1,4,4)  # (1, 4, 4)
    
    # render the SAR images for each pose
    sar = sar_render_image( mesh_path, # fname
                            num_pulse, # num_pulses
                            target_poses, # poses
                            azimuth_spread, # azimuth spread

                            spatial_bw = spatial_bw,
                            spatial_fs = spatial_fs,
                            waveform = waveform,
                            snr_db = snr_db,
                            noise_type = noise_type,
                            speckle_correlation_length = speckle_correlation_length,
                            speckle_strength = speckle_strength,
                            wavelength=wavelength,
                            use_sig_magnitude=use_sig_magnitude,

                            override_obj_path = override_obj_path,

                            debug_gif=debug_gif, # debug gif
                            debug_gif_suffix = suffix,

                            imaging_algorithm=imaging_algorithm,
                            cbp_batch_size = cbp_batch_size,
                            signal_interpolation = signal_interpolation,
                            trajectory_type=trajectory_type,
                            trajectory_noise_var = trajectory_noise_var,
                            mesh_scale = mesh_scale,
                            make_ground = make_ground,
                            num_bounce = num_bounce,
                            object_x_flip = object_x_flip,
                            object_rotate_xyz = object_rotate_xyz,

                            # image size stuff
                            image_width = image_width,
                            image_height = image_height,
                            image_plane_width = image_plane_width,
                            image_plane_height = image_plane_height,
                            grid_width = grid_width,
                            grid_height = grid_height,
                            n_ray_width = n_ray_width,
                            n_ray_height = n_ray_height,
                            # range_near = range_near,
                            # range_far = range_far,
                            region_radius = region_radius,

                            obj_raidsa = obj_raidsa,
                            ground_raidsa = ground_raidsa,
    ) # (1,H,W)

    # save raw SAR amplitude so downstream stitching can use a shared color scale
    sar_amp = sar.squeeze(0).cpu().numpy()  # (H,W) raw amplitude
    if log_scale:
        sar_amp = np.log1p(sar_amp)

    # plot the SAR image next to the RGB image
    sar = torch.tile(sar, (3,1,1)).permute(1,2,0)  # (H,W,3)
    if log_scale:
        sar = torch.log1p(sar)
    sar = (sar - sar.min()) / (sar.max() - sar.min()) * 255.0  # normalize to [0, 255]
    sar = sar.cpu().numpy().astype(np.uint8)  # convert to uint8
    sar = cv2.resize(sar, (rgb.shape[1], rgb.shape[0]))  # (H,W,3)
    image = np.concatenate((rgb, sar), axis=1)  # concatenate RGB and SAR images

    # write azimuth and elevation at thee top left of the image
    image = PIL.Image.fromarray(image)  # convert to PIL image
    pose_info = extract_pose_info(torch.tensor(pose))  # extract pose info
    az, el = pose_info[6].item(), pose_info[5].item()
    draw_str = 'Az: %.1f, El: %.1f' % (az, el)
    draw = ImageDraw.Draw(image)
    draw.text((10, 10), draw_str, fill=(0, 0, 0))

    if suffix is None:
        path = get_next_path('figures/sar_rgb_image.png')
        npy_path = path[:-4] + '.npy'
    else:
        path = 'figures/sar_rgb_image_%s.png'%(suffix)
        npy_path = 'figures/sar_amp_%s.npy'%(suffix)
    image.save(path)  # save the image
    np.save(npy_path, sar_amp)
    print('Saved SAR and RGB image to: ', path)




def multi_param_sar_experiment(param_dict, default_kwargs, experiment_name="experiment", seed=8134,
                               custom_title_strings=None):
    """
    A modular function to run experiments by varying multiple parameters together

    Args:
        param_dict (dict): Dictionary where each key is a parameter name and value is a list/array of values.
                          All lists/arrays must have the same length.
        default_kwargs (dict): Default arguments for render_random_image. Its
            'compression'/'db_floor'/'asinh_k_ratio' entries decide the stitched figure's display
            instead of being forwarded to render_random_image, and every panel is referenced to
            its own peak rather than to the sweep's brightest panel -- see
            paper_figure_layout.panel_display, which the side scan suite shares.
        experiment_name (str): Name of the experiment for saving files
        seed (int): Random seed for reproducibility
    """
    # Verify all parameter arrays have the same length
    lengths = [len(vals) for vals in param_dict.values()]
    if not all(l == lengths[0] for l in lengths):
        raise ValueError("All parameter arrays must have the same length")
    n_experiments = lengths[0]

    # display settings are decided by default_kwargs, not forwarded to render_random_image
    default_kwargs = default_kwargs.copy()
    compression = default_kwargs.pop('compression', 'linear')
    db_floor = default_kwargs.pop('db_floor', -60.0)
    asinh_k_ratio = default_kwargs.pop('asinh_k_ratio', 0.1)

    # Create parameter names string for labeling
    param_names = "_".join(param_dict.keys())

    # remove this experiment's files from a previous run. Matching on the sar_ prefix as well as
    # the name keeps a name this suite shares with another suite (wavelength, sphere_size) from
    # deleting that suite's figures out of the same directory.
    for f in os.listdir('figures'):
        if f.startswith('sar_') and experiment_name in f and (f.endswith('.png') or f.endswith('.npy')):
            os.remove(os.path.join('figures', f))

    # create strings to title each experiment
    if custom_title_strings is None:
        experiment_strings = []
        for i in range(n_experiments):
            param_str_parts = []
            for param_name, param_vals in param_dict.items():
                try:
                    try:
                        val = float(param_vals[i])
                        if val < 0.1:
                            param_str_parts.append("%s%.2e" % (param_name, val))
                        else:
                            param_str_parts.append("%s%.2f" % (param_name, val))
                    except(ValueError):
                        param_str_parts.append(f"{param_name}{param_vals[i]}")

                except(TypeError):
                    param_str_parts.append(f"{param_name}{param_vals[i]}")
            experiment_strings.append('_'.join(param_str_parts))
    else:
        experiment_strings = custom_title_strings

    # generate the images for each parameter combination
    for i in range(n_experiments):
        # set the random seed
        np.random.seed(seed)
        torch.manual_seed(seed)

        # update the kwargs with the current parameter values
        kwargs = default_kwargs.copy()
        for param_name, param_vals in param_dict.items():
            kwargs[param_name] = param_vals[i]

        # Add a numeric ID to ensure correct sorting.
        # Sanitize the title for use in a filename: '/' (and '\\') are path
        # separators, so a title like "Scale: 1/2" must not leak into the path.
        safe_title = experiment_strings[i].replace('/', '_').replace('\\', '_')
        kwargs['suffix'] = f"{experiment_name}_{i:03d}_{safe_title}"
        
        # render the image with the current parameters
        render_random_image(**kwargs)

    # find all raw SAR amplitude arrays saved for this experiment
    npy_files = [f for f in os.listdir('figures') if f'sar_amp_{experiment_name}' in f and f.endswith('.npy')]

    # Extract the figure ID (the 3-digit number after experiment_name_)
    npy_ids = [int(f.split(experiment_name + '_')[1][:3]) for f in npy_files]

    # Sort files by the figure ID
    sorted_npy = [f for _, f in sorted(zip(npy_ids, npy_files))]

    # Each panel gets its own colorbar in its own display units, referenced to its own peak as
    # the side scan figures are: a sweep like Fs or sphere size moves the level by orders of
    # magnitude, and referencing the dim panels to the brightest one left them nearly black. The
    # level is not lost, since each colorbar's label names that panel's own raw peak.
    sar_arrays = [np.load(os.path.join('figures', f)) for f in sorted_npy]
    plot_arrays, vmins, vmaxs, cbar_labels, tick_fmts = [], [], [], [], []
    for arr in sar_arrays:
        panel, vmin, vmax, cbar_label, tick_fmt = panel_display(
            arr, compression=compression, db_floor=db_floor, asinh_k_ratio=asinh_k_ratio)
        plot_arrays.append(panel)
        vmins.append(vmin)
        vmaxs.append(vmax)
        cbar_labels.append(cbar_label)
        tick_fmts.append(tick_fmt)

    path = f'figures/sar_stitched_{experiment_name}.png'
    stitch_panels(
        plot_arrays,
        experiment_strings,
        path,
        cmap='gray',
        vmin=vmins,
        vmax=vmaxs,
        cbar_label=cbar_labels,
        cbar_tick_fmt=tick_fmts,
    )

