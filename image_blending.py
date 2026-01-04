import numpy as np
from scipy.ndimage import convolve
from PIL import Image
import os
import matplotlib.pyplot as plt


def get_blur_vector():
    blur_vec = np.array([1, 4, 6, 4, 1], dtype=np.float64)
    blur_vec /= 16.0
    return blur_vec.reshape(1, 5)


def reduce(img):
    """
    Reduces the image by 0.5 using a Gaussian filter
    """
    kernel_x = get_blur_vector()
    kernel_y = kernel_x.T

    if img.ndim == 3:
        blurred_img = np.zeros_like(img)
        for channel in range(3):
            horizontally_blurred = convolve(img[:, :, channel], kernel_x, mode='mirror')
            fully_blurred = convolve(horizontally_blurred, kernel_y, mode='mirror')
            blurred_img[:, :, channel] = fully_blurred
    else:
        horizontally_blurred = convolve(img, kernel_x, mode='mirror')
        blurred_img = convolve(horizontally_blurred, kernel_y, mode='mirror')

    reduced_image = blurred_img[::2, ::2]
    return reduced_image


def expand(img):
    blur_vec = get_blur_vector() * 2
    if img.ndim == 3:
        rows, cols, channels = img.shape
        expanded_img = np.zeros((rows * 2, cols * 2, channels), dtype=np.float64)
        expanded_img[::2, ::2, :] = img
    else:
        rows, cols = img.shape
        expanded_img = np.zeros((rows * 2, cols * 2), dtype=np.float64)
        expanded_img[::2, ::2] = img

    if img.ndim == 3:
        blurred_expanded_img = np.zeros_like(expanded_img)
        for channel in range(3):
            horizontally_blurred = convolve(expanded_img[:, :, channel], blur_vec, mode='mirror')
            vertically_blurred = convolve(horizontally_blurred, blur_vec.T, mode='mirror')
            blurred_expanded_img[:, :, channel] = vertically_blurred
    else:
        horizontally_blurred = convolve(expanded_img, blur_vec, mode='mirror')
        blurred_expanded_img = convolve(horizontally_blurred, blur_vec.T, mode='mirror')

    return blurred_expanded_img


def build_gaussian_pyramid(img, max_levels):
    gaussian_pyramid = [img]
    for _ in range(max_levels - 1):
        new_img = reduce(gaussian_pyramid[-1])
        gaussian_pyramid.append(new_img)
    return gaussian_pyramid


def build_laplacian_pyramid(img, max_levels):
    gaussian_pyramid = build_gaussian_pyramid(img, max_levels)
    laplacian_pyramid = []
    for i in range(max_levels - 1):
        gaussian = gaussian_pyramid[i]
        gaussian_next = gaussian_pyramid[i + 1]
        gaussian_expanded = expand(gaussian_next)

        rows, cols = gaussian.shape[:2]
        gaussian_expanded = gaussian_expanded[:rows, :cols]
        laplacian = gaussian - gaussian_expanded
        laplacian_pyramid.append(laplacian)
    laplacian_pyramid.append(gaussian_pyramid[-1])

    return laplacian_pyramid


def laplacian_pyramid_to_image(laplacian_pyramid):
    img = laplacian_pyramid[-1]
    for i in range(len(laplacian_pyramid) - 2, -1, -1):
        img = expand(img)
        rows, cols = laplacian_pyramid[i].shape[:2]
        img = img[:rows, :cols]
        img += laplacian_pyramid[i]
    return img


def pyramid_blend(img1, img2, mask, max_levels):
    laplacian_pyramid1 = build_laplacian_pyramid(img1, max_levels)
    laplacian_pyramid2 = build_laplacian_pyramid(img2, max_levels)

    mask = mask.astype(np.float64)
    if mask.max() > 1.0:
        mask = mask / 255.0

    gaussian_mask = build_gaussian_pyramid(mask, max_levels)

    output_laplacian_pyramids = []
    for i in range(len(laplacian_pyramid1)):
        level_mask = gaussian_mask[i]
        if img1.ndim == 3 and level_mask.ndim == 2:
            level_mask = level_mask[:, :, np.newaxis]

        blended_level = laplacian_pyramid1[i] * level_mask + \
                        (laplacian_pyramid2[i] * (1 - level_mask))
        output_laplacian_pyramids.append(blended_level)

    blended_image = laplacian_pyramid_to_image(output_laplacian_pyramids)
    return np.clip(blended_image, 0, 1)


def read_image(filename):
    img_pil = Image.open(filename).convert('RGB')

    img_np = np.asarray(img_pil)

    if img_np.dtype == np.uint8:
        img_np = img_np.astype(np.float64) / 255.0

    return img_np

def hybrid_image(img1, img2, max_levels=5):
    low_freq_img2 = img2
    for _ in range(max_levels):
        low_freq_img2 = reduce(low_freq_img2)

    for _ in range(max_levels):
        low_freq_img2 = expand(low_freq_img2)

    rows, cols = img2.shape[:2]
    low_freq_img2 = low_freq_img2[:rows, :cols]

    low_freq_img1 = img1
    for _ in range(max_levels):
        low_freq_img1 = reduce(low_freq_img1)
    for _ in range(max_levels):
        low_freq_img1 = expand(low_freq_img1)

    rows, cols = img1.shape[:2]
    low_freq_img1 = low_freq_img1[:rows, :cols]

    high_freq_img1 = img1 - low_freq_img1

    hybrid = low_freq_img2 + high_freq_img1
    return np.clip(hybrid, 0, 1)


def visualize_pyramids(img, max_levels, filename_pref):
    # Build Pyramids
    gauss_pyr = build_gaussian_pyramid(img, max_levels)
    laplacian_pyr = build_laplacian_pyramid(img, max_levels)

    # Plot Gaussian Pyramid
    plt.figure(figsize=(12, 4))
    for i in range(max_levels):
        plt.subplot(1, max_levels, i + 1)
        plt.imshow(gauss_pyr[i], cmap='gray')
        plt.title(f'G_{i}')
        plt.axis('off')
    plt.savefig(f"outputs/{filename_pref}_gaussian.png")
    plt.close()
    # Plot Laplacian Pyramid
    plt.figure(figsize=(12, 4))
    for i in range(max_levels):
        plt.subplot(1, max_levels, i + 1)
        # Laplacian has negative values, so we use abs for visualization
        display_lap = np.abs(laplacian_pyr[i])

        if display_lap.max() > 0:
            display_lap = display_lap / display_lap.max()

        plt.imshow(display_lap, cmap='gray')
        plt.title(f'L_{i}')
        plt.axis('off')
    plt.savefig(f"outputs/{filename_pref}_laplacian.png")
    plt.close()

def plot_fft_spec(img, label):
    # Convert to grayscale for FFT
    if img.ndim == 3:
        img = np.mean(img, axis=2)
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 *np.log(np.abs(fshift))
    plt.figure()
    plt.imshow(magnitude_spectrum, cmap='gray')
    plt.title(f'Magnitude Spectrum: {label}')
    plt.axis('off')
    plt.savefig(f"outputs/fft_{label}.png")

if __name__ == "__main__":
    if not os.path.exists("outputs"):
        os.mkdir("outputs")

    print("---Using Ninja to blend---")

    try:
        im2_pil = Image.open("inputs/im2.jpg").convert('RGB')
        target_size = im2_pil.size  # (Width, Height)
        print(f"Target Size established from im2: {target_size}")

        im1_pil = Image.open("inputs/im1.jpg").convert('RGB')
        if im1_pil.size != target_size:
            print(f"Resizing im1 from {im1_pil.size} to {target_size}...")
            im1_pil = im1_pil.resize(target_size, Image.Resampling.LANCZOS)

        mask_pil = Image.open("inputs/mask.jpg").convert('L')
        if mask_pil.size != target_size:
            print(f"Resizing mask from {mask_pil.size} to {target_size}...")
            mask_pil = mask_pil.resize(target_size, Image.Resampling.NEAREST)

        img2 = np.asarray(im2_pil).astype(np.float64) / 255.0
        img1 = np.asarray(im1_pil).astype(np.float64) / 255.0
        mask = np.asarray(mask_pil).astype(np.float64) / 255.0

        result = pyramid_blend(img1, img2, mask, max_levels=5)

        result_uint8 = (result * 255).astype(np.uint8)
        Image.fromarray(result_uint8).save('outputs/blending_fail.jpg')

        print("Success! Saved to outputs/blending_success.jpg")

        plt.figure(figsize=(10, 10))
        plt.imshow(result)
        plt.axis('off')
        plt.show()

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

    try:
        im1_task2 = read_image("inputs/xjp.png")
        im2_task2 = read_image("inputs/pooh.png")

        im1_pil = Image.fromarray((im1_task2 * 255).astype(np.uint8))
        im2_pil = Image.fromarray((im2_task2 * 255).astype(np.uint8))

        target_size = im2_pil.size
        if im1_pil.size != target_size:
            im1_pil = im1_pil.resize(target_size, Image.Resampling.LANCZOS)
            im1_task2 = np.asarray(im1_pil).astype(np.float64) / 255.0

        result = hybrid_image(im1_task2, im2_task2, max_levels=3)

        result_uint8 = (result * 255).astype(np.uint8)
        Image.fromarray(result_uint8).save('outputs/hybrid_fail.jpg')

        print("Hybrid image saved to outputs/hybrid.jpg")

        plt.figure(figsize=(10, 10))
        plt.imshow(result)
        plt.axis('off')
        plt.show()

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()

    good_result = read_image("outputs/blending_success.jpg")
    bad_result = read_image("outputs/blending_fail.jpg")

    plot_fft_spec(good_result, "Good_Blend_Output")
    plot_fft_spec(bad_result, "Bad_Blend_Output")
    bad_input_1 = read_image("inputs/im1.jpg")
    bad_input_2 = read_image("inputs/im2.jpg")
    visualize_pyramids(bad_input_1, max_levels=5, filename_pref="Bad_Input_A")
    visualize_pyramids(bad_input_2, max_levels=5, filename_pref="Bad_Input_B")