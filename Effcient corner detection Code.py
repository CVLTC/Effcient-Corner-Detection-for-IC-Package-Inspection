# Zyb
# 2026/1/30 15:17
# Effcient corner detection Code
# import matplotlib; matplotlib.use('TkAgg') ;import matplotlib.pyplot as plt
import numpy as np
import cv2
import time
import csv
import pandas as pd
import concurrent.futures
import matplotlib.pyplot as plt


def fast_local_cv(image, d):
    m, n = image.shape
    img_padded = np.pad(image, ((d + 1, d + 1), (d + 1, d + 1)), mode='symmetric')
    img_squared = img_padded ** 2
    integral_img = np.cumsum(np.cumsum(img_padded, axis=0), axis=1)
    integral_img_squared = np.cumsum(np.cumsum(img_squared, axis=0), axis=1)
    var = np.zeros_like(image, dtype=np.float64)
    N = (2 * d + 1) ** 2
    for i in range(m):
        for j in range(n):
            i1, j1 = i + d + 1, j + d + 1
            sumi2 = integral_img_squared[i1 + d, j1 + d] + integral_img_squared[i1 - d - 1, j1 - d - 1] - \
                    integral_img_squared[i1 + d, j1 - d - 1] - integral_img_squared[i1 - d - 1, j1 + d]
            sumi = integral_img[i1 + d, j1 + d] + integral_img[i1 - d - 1, j1 - d - 1] - \
                   integral_img[i1 + d, j1 - d - 1] - integral_img[i1 - d - 1, j1 + d]
            mean_local = sumi / N
            if mean_local == 0 or mean_local == 255:
                mean_local = 128
            var[i, j] = (sumi2 - sumi ** 2 / N) / (N - 1)

    return np.sqrt(var) / mean_local if mean_local != 0 else 0


def circle(row, col):
    if row < 3 or col < 3:
        return False
    point1 = (row - 3, col)
    point3 = (row - 2, col + 2)
    point5 = (row, col + 3)
    point7 = (row + 2, col + 2)
    point9 = (row + 3, col)
    point11 = (row + 2, col - 2)
    point13 = (row, col - 3)
    point15 = (row - 2, col - 2)
    return [point1, point3, point5, point7, point9, point11, point13, point15]


def detect(image, pre_points, b_list):
    rows, cols = image.shape
    x_values = np.zeros((rows, cols))
    threshold_values = np.zeros((rows, cols))
    pre_corners = []
    for point in pre_points:
        row, col = point

        if min0 <= int(image[row][col]) < l1:
            a = int(1 * int(image[row][col]))
        elif l1 <= int(image[row][col]) < l2:
            a = int(0.25 * int(image[row][col]))
        elif l2 <= int(image[row][col]) < max0:
            a = int(0.1 * int(image[row][col]))

        x = J3_normalized[row, col]
        x_values[row, col] = x
        if min1 < x <= t1:
            threshold = a * x + b_list[0]
        elif t1 < x <= t2:
            threshold = a * x + b_list[1]
        elif t2 < x <= max1:
            threshold = a * x + b_list[2]
        else:
            threshold = 12.0
        threshold_values[row, col] = threshold
        # thresholds.append(threshold)  #1
        if is_corner(image, row, col, threshold):
            pre_corners.append((row, col))
    return pre_corners


def is_corner(image, row, col, threshold):
    rows, cols = image.shape[:2]
    if row < 3 or col < 3 or row >= rows - 3 or col >= cols - 3:
        return False
    intensity = int(image[row][col])
    ROI = circle(row, col)
    intensity1 = int(image[ROI[0]])
    intensity5 = int(image[ROI[2]])
    intensity9 = int(image[ROI[4]])
    intensity13 = int(image[ROI[6]])
    countMore = 0
    countMore1 = 0
    consecutive_count = 0

    if abs(intensity1 - intensity) > threshold: countMore += 1
    if abs(intensity9 - intensity) > threshold: countMore += 1
    if abs(intensity5 - intensity) > threshold: countMore1 += 1
    if abs(intensity13 - intensity) > threshold: countMore1 += 1
    if countMore >= 1 and countMore1 >= 1:
        for point in ROI:
            row, col = point
            pixel_value = int(image[row][col])
            if abs(pixel_value - intensity) > threshold:
                consecutive_count += 1
                if 3 <= consecutive_count < 8:
                    return True
            else:
                consecutive_count = 0
    return False


def harris_detect(image, pre_corners):
    final_corners = []
    R_arr = np.zeros(image.shape, dtype=np.float32)
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    grad_xx = sobel_x ** 2
    grad_yy = sobel_y ** 2
    grad_xy = sobel_x * sobel_y

    grad_xx_smoothed = cv2.GaussianBlur(grad_xx, (3, 3), sigmaX=2)
    grad_yy_smoothed = cv2.GaussianBlur(grad_yy, (3, 3), sigmaX=2)
    grad_xy_smoothed = cv2.GaussianBlur(grad_xy, (3, 3), sigmaX=2)

    trace_M = grad_xx_smoothed + grad_yy_smoothed
    det_M = grad_xx_smoothed * grad_yy_smoothed - grad_xy_smoothed ** 2
    R = (det_M / (trace_M + 0.0001))

    h, w = image.shape[:2]
    # WITH_NMS = False
    WITH_NMS = False
    R_max = np.max(R)
    print(f"the biggest R={R_max}")

    threshold = 0.08
    # threshold = 0.05
    i = 0
    for y, x in pre_corners:
        i += 1
        if 1 <= x < w - 1 and 1 <= y < h - 1:
            if WITH_NMS:
                if R[y, x] > threshold * R_max and R[y, x] == np.max(R[y - 2:y + 3, x - 2:x + 3]):
                    final_corners.append((y, x))
            else:

                # print(f"{y,x}:{R[y, x]}")
                if R[y, x] > R_max * threshold:
                    R_arr[y, x] = R[y, x]
                    # final_corners.append((y, x))
    # print(i)
    return R_arr


def corner_nms4(dataIn, radius=4, maxCount=None):
    data = dataIn.copy()
    rows, cols = data.shape
    out_arr = np.zeros(data.shape)
    count = 0

    distance = np.zeros((radius * 2 + 1, radius * 2 + 1))
    x_label = np.arange(-radius, radius + 1)
    y_label = np.arange(-radius, radius + 1)
    for i in range(0, 2 * radius + 1):
        distance[i, :] = x_label[i] ** 2 + y_label ** 2
    x, y = np.where(distance <= radius ** 2)
    mask_x, mask_y = x - radius, y - radius

    while np.max(data) > 0:
        r, c = np.unravel_index(data.argmax(), data.shape)
        zone_r, zone_c = r + mask_x, c + mask_y
        index1 = np.logical_and(zone_r >= 0, zone_r < rows)
        index2 = np.logical_and(zone_c >= 0, zone_c < cols)
        index = np.logical_and(index1, index2)
        zone_r, zone_c = zone_r[index], zone_c[index]
        out_arr[r, c] = data[r, c]
        data[zone_r, zone_c] = 0
        count += 1
        if maxCount is not None and count >= maxCount:
            break

    return np.argwhere(out_arr != 0)


def mark_corners1(image, pre_corners):
    marked_image = image.copy()
    for pointing in pre_corners:
        y, x = pointing
        marked_image[y, x] = [0, 0, 255]
    return marked_image


filename = 'input/408x422/2-1_1_removeline.tif'

image0 = cv2.imread(filename)
image = cv2.cvtColor(image0, cv2.COLOR_BGR2GRAY)
image = image.astype(np.float64)
b_list = [12, 6, -3]

d = 1
max0 = image.max()
min0 = image.min()

l1 = (2 * min0 + max0) / 3
l2 = (2 * max0 + min0) / 3

min1 = 0.2
max1 = 0.9
t1 = (2 * min1 + max1) / 3
t2 = (2 * max1 + min1) / 3

start_time = time.time()
J3 = fast_local_cv(image, d)
end_time = time.time()
print(f'total_time={end_time - start_time}s')

J3_normalized = J3 / np.max(J3)

pre_points1 = np.argwhere((0.0 <= J3_normalized) & (J3_normalized < 0.1))
pre_points2 = np.argwhere((0.1 <= J3_normalized) & (J3_normalized < 0.2))
pre_points3 = np.argwhere((0.2 <= J3_normalized) & (J3_normalized < 0.3))
pre_points4 = np.argwhere((0.3 <= J3_normalized) & (J3_normalized < 0.4))
pre_points5 = np.argwhere((0.4 <= J3_normalized) & (J3_normalized < 0.5))
pre_points6 = np.argwhere((0.5 <= J3_normalized) & (J3_normalized < 0.6))
pre_points7 = np.argwhere((0.6 <= J3_normalized) & (J3_normalized < 0.7))
pre_points8 = np.argwhere((0.7 <= J3_normalized) & (J3_normalized < 0.8))
pre_points9 = np.argwhere((0.8 <= J3_normalized) & (J3_normalized < 0.9))
pre_points10 = np.argwhere((0.9 <= J3_normalized) & (J3_normalized < 1.0))
pre_points11 = np.argwhere((0.0 <= J3_normalized) & (J3_normalized <= 1.0))

pre_points = np.argwhere((min1 <= J3_normalized) & (J3_normalized <= max1))
pre_points = [point for point in pre_points if
              point[0] > 3 and point[1] > 3 and point[0] < image.shape[0] - 3 and point[1] < image.shape[1] - 3]
print(f"pre:{len(pre_points)}")

start_time1 = time.time()
pre_corners = detect(image, pre_points, b_list)
end_time1 = time.time()
print(f'total_time1={end_time1 - start_time1}s')
print('improved fast:', len(pre_corners))

h, w = image.shape[:2]
start_time2 = time.time()
res = harris_detect(image, pre_corners)
final_corners = corner_nms4(res)
end_time2 = time.time()
print(f'total_time2={end_time2 - start_time2}s')
print('Final corner:', len(final_corners))
marked_image0 = mark_corners1(image0, pre_points)
marked_image1 = mark_corners1(image0, pre_corners)
marked_image2 = mark_corners1(image0, final_corners)

cv2.namedWindow('Detected Corners0', cv2.WINDOW_NORMAL)
cv2.imshow('Detected Corners0', marked_image0)
cv2.namedWindow('Detected Corners1', cv2.WINDOW_NORMAL)
cv2.imshow('Detected Corners1', marked_image1)
cv2.namedWindow('Detected Corners2', cv2.WINDOW_NORMAL)
cv2.imshow('Detected Corners2', marked_image2)
cv2.waitKey(0)
cv2.destroyAllWindows()

