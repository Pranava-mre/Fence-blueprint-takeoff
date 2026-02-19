import os
import cv2
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from dotenv import load_dotenv

load_dotenv(dotenv_path="C:\\Users\\pstanam.MRX\\Projects Coding\\Fence blueprint\\.env")

def yolo_normalized_to_pixels(txt_path = str, image_path =str, output_txt_path=None)-> str:
    """
    This Function Converts YOLO normalized labels to pixel coordinates.

    Args:
        txt_path (str): Path to the YOLO normalized label file.
        image_path (str): Path to the image file.
        output_txt_path (str, optional): Path to save the pixel coordinate labels. Defaults to None.

    Returns:
        str: Path to the saved pixel coordinate label file.

    Example:
        >>> pixel_path = yolo_normalized_to_pixels("labels.txt", "image.jpg")
        >>> print(pixel_path)
        "labels_pixels.txt"
    """
    if output_txt_path is None:
        output_txt_path = txt_path.replace(".txt", "_pixels.txt")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found at given path")
    img_h, img_w = img.shape[:2]
    with open(txt_path, "r") as f:
        lines = f.readlines()
    pixel_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, x_n, y_n, w_n, h_n = parts
        x_px = float(x_n) * img_w
        y_px = float(y_n) * img_h
        w_px = float(w_n) * img_w
        h_px = float(h_n) * img_h
        pixel_lines.append(f"{cls} {int(x_px)} {int(y_px)} {int(w_px)} {int(h_px)}\n")
    with open(output_txt_path, "w") as f:
        f.writelines(pixel_lines)
    return output_txt_path

def get_color(name: str, default=(255, 255, 255)):
    """
    This Function Converts a color name to a BGR tuple. If the name is not recognized, it returns the default color.
    Args:        
        name (str): Name of the color (e.g., "red", "green", "blue", "yellow", etc.)
        default (tuple): Default BGR color tuple to return if name is not recognized. Defaults to (255, 255, 255) (white).
    Returns:
        tuple: BGR color tuple corresponding to the given name, or the default if not recognized.   
    Example:
        >>> color = get_color("red")
        (0, 0, 255)
    """
    NAMED_COLORS_BGR = {
        "red":    (0, 0, 255),
        "green":  (0, 255, 0),
        "blue":   (255, 0, 0),
        "white":  (255, 255, 255),
        "black":  (0, 0, 0),
        "yellow": (0, 255, 255),
        "cyan":   (255, 255, 0),
        "magenta":(255, 0, 255),
        "orange": (0, 165, 255),
        "purple": (128, 0, 128),  # approximate
        "gray":   (128, 128, 128)
    }
    return NAMED_COLORS_BGR.get(name.strip().lower(), default)

def build_two_neighbor_graph(points = np.ndarray) -> list:
    """
    This Function Builds a graph where each point is connected to its 2 nearest neighbors, forming a linked-list style structure.

    Args:
        Points (np.ndarray): Array of points.

    Returns:
        list: List of edges representing the graph.

    Example:
        >>> edges = build_two_neighbor_graph(np.array([[0,0], [1,1], [2,2]]))
        >>> print(edges)
        [(0,1), (1,2), (0,2)]
    """
    points = np.array(points)
    N = len(points)
    degree = {i:0 for i in range(N)}
    edges = []
    for i in range(N):
        for j in range(i+1, N):
            d = np.linalg.norm(points[i] - points[j])
            edges.append((d, i, j))
    edges.sort(key=lambda x: x[0])
    connections = []
    for d,i,j in edges:
        if degree[i] < 2 and degree[j] < 2:
            connections.append((i,j))
            degree[i] += 1
            degree[j] += 1
    return connections

def edges_to_coordinates(edges = list, points = np.ndarray) -> list:
    """
    This Function Converts edge indices to coordinate pairs.

    Args:
        edges (list): List of edges as index pairs.
        points (np.ndarray): Array of points.

    Returns:
        list: List of coordinate pairs corresponding to the edges.

    Example:
        >>> pairs= edges_to_coordinates([(0,1), (1,2), (0,2)], np.array([[0,0], [1,1], [2,2]]))
        >>> print(pairs)
        [((0.0, 0.0), (1.0, 1.0)), ((1.0, 1.0), (2.0, 2.0)), ((0.0, 0.0), (2.0, 2.0))]
    """
    pairs = []
    for i,j in edges:
        p1 = (float(points[i][0]), float(points[i][1]))
        p2 = (float(points[j][0]), float(points[j][1]))
        pairs.append((p1,p2))
    return pairs

def snap_to_skeleton(pt=tuple, skel = np.ndarray, max_radius=int(os.getenv("BOUNDARY_MAX_SNAP_RADIUS", 20))) -> tuple:
    """
    This Function calculates the nearest no 0 pixel near tot he given point in the skeletonized image and returns its coordinates. If no pixel is found within the max_radius, it raises an error.

    Args:
        pt (tuple): The point (x, y) to snap to the skeleton.
        skel (np.ndarray): The skeletonized image.
        max_radius (int): Maximum radius to search for a skeleton pixel.

    Returns:
        tuple: Coordinates of the nearest skeleton pixel.

    Example:
        >>> skel_point = snap_to_skeleton((10, 10), np.array([[0,0], [0,1], [2,1]]))
        >>> print(skel_point)
        (0, 1)
    """
    ys, xs = np.where(skel > 0)
    d2 = (xs - pt[0])**2 + (ys - pt[1])**2
    idx = np.argmin(d2)

    if d2[idx] > max_radius**2:
        raise ValueError("No line found near this point")

    return (xs[idx], ys[idx])

def smooth_path(path = list, k=int(os.getenv("BOUNDARY_SMOOTH_K", 5))) -> list:
    """
    This Function smooths a path of points using a moving average filter with kernel size k.

    Args:
        path (list): List of (x, y) coordinates representing the path.
        k (int): Kernel size for smoothing.

    Returns:
        list: Smoothed path as a list of (x, y) coordinates.

    Example:
        >>> smoothed_path = smooth_path([(0, 0), (0, 1), (2, 1)], k=3)
        >>> print(smoothed_path)
        [(0, 0), (0, 0), (1, 1)]
    """
    xs = np.array([p[0] for p in path])
    ys = np.array([p[1] for p in path])

    kernel = np.ones(k)/k
    xs_s = np.convolve(xs, kernel, mode="same")
    ys_s = np.convolve(ys, kernel, mode="same")

    return list(zip(xs_s.astype(int), ys_s.astype(int)))

def compute_path_length(path = list)-> float:
    """
    This Function calculates the length of the path traced by the points given in pixels

    Args:
        Path (list): List of (x, y) coordinates representing the path.

    Returns:
        length (float): Length of the path in pixels.

    Example:
        >>> path_length = compute_path_length([[0,0], [0,1], [2,1]])
        >>> print(path_length)
        3.0
    """
    length = 0.0

    for i in range(len(path)-1):
        x1, y1 = path[i]
        x2, y2 = path[i+1]

        dx = x2 - x1
        dy = y2 - y1

        length += np.sqrt(dx*dx + dy*dy)

    return length

def Build_skeleton_and_graph_1(image_path =str):
    """
    This Function Builds version 1 of a skeletonized graph from the input image.

    Args:
        image_path (str): Path to the input image file.
    Returns:
        tuple: A tuple containing the original image, the skeletonized image, and the graph.

    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5)), int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5))), 0)
    binary = cv2.adaptiveThreshold(
        gray,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(os.getenv("BOUNDARY_THRESH_BLOCKSIZE", 2)),int(os.getenv("BOUNDARY_THRESH_C", 5))                        
    )
    thick_kernel = np.ones((int(os.getenv("BOUNDARY_THICK_KERNEL_SIZE", 3)), int(os.getenv("BOUNDARY_THICK_KERNEL_SIZE", 3))), np.uint8)
    binary = cv2.dilate(binary, thick_kernel, iterations=2)
    kernel = np.ones((int(os.getenv("BOUNDARY_KERNEL_SIZE", 3)), int(os.getenv("BOUNDARY_KERNEL_SIZE", 3))),np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    skel = skeletonize(binary>0)
    skel = (skel*255).astype(np.uint8)
    G = nx.Graph()
    h,w = skel.shape
    for y in range(h):
        for x in range(w):
            if skel[y,x]:
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        ny,nx2=y+dy,x+dx
                        if 0<=ny<h and 0<=nx2<w:
                            if skel[ny,nx2]:
                                wgt = gray[y,x]
                                G.add_edge((x,y),(nx2,ny),weight=wgt)
    return skel, G

def Build_skeleton_and_graph_2(image_path =str)-> tuple:
    """
    This Function Builds version 2 of a skeletonized graph from the input image.

    Args:
        image_path (str): Path to the input image file.
    Returns:
        tuple: A tuple containing the original image, the skeletonized image, and the graph.

    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5)), int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5))), 0)          #gaussian blur to reduce noise
    binary = cv2.adaptiveThreshold(
        gray,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(os.getenv("BOUNDARY_THRESH_BLOCKSIZE", 2)),int(os.getenv("BOUNDARY_THRESH_C", 5))                                # thresh block size,thresh c
    )
    close_k = np.ones((int(os.getenv("BOUNDARY_CLOSE_KERNEL_SIZE", 2)), int(os.getenv("BOUNDARY_CLOSE_KERNEL_SIZE", 2))),np.uint8)
    open_k  = np.ones((int(os.getenv("BOUNDARY_OPEN_KERNEL_SIZE", 2)), int(os.getenv("BOUNDARY_OPEN_KERNEL_SIZE", 2))),np.uint8) 
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
    # num, labels, stats, _ = cv2.connectedComponentsWithStats(binary,8)
    # clean = np.zeros_like(binary)
    # for i in range(1,num):
    #     if stats[i,cv2.CC_STAT_AREA] >= int(os.getenv("BOUNDARY_MIN_COMPONENT_AREA", 1)): 
    #         clean[labels==i] = 255
    # binary = clean
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    skel = skeletonize(binary>0)
    skel = (skel*255).astype(np.uint8)
    G = nx.Graph()
    h,w = skel.shape
    for y in range(h):
        for x in range(w):
            if skel[y,x]:
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        ny,nx2=y+dy,x+dx
                        if 0<=ny<h and 0<=nx2<w:
                            if skel[ny,nx2]:
                                wgt = gray[y,x]
                                G.add_edge((x,y),(nx2,ny),weight=wgt)
    return skel, G

def Build_skeleton_and_graph_3(image_path =str)-> tuple:
    """
    This Function Builds version 3 of a skeletonized graph from the input image.

    Args:
        image_path (str): Path to the input image file.
    Returns:
        tuple: A tuple containing the original image, the skeletonized image, and the graph.

    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5)), int(os.getenv("BOUNDARY_GAUSSIAN_BLUR_KERNEL_SIZE", 5))), 0)          #gaussian blur to reduce noise
    binary = cv2.adaptiveThreshold(
        gray,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(os.getenv("BOUNDARY_THRESH_BLOCKSIZE", 2)),int(os.getenv("BOUNDARY_THRESH_C", 5))                                # thresh block size,thresh c
    )
    close_k = np.ones((int(os.getenv("BOUNDARY_CLOSE_KERNEL_SIZE", 2)), int(os.getenv("BOUNDARY_CLOSE_KERNEL_SIZE", 2))),np.uint8)
    open_k  = np.ones((int(os.getenv("BOUNDARY_OPEN_KERNEL_SIZE", 2)), int(os.getenv("BOUNDARY_OPEN_KERNEL_SIZE", 2))),np.uint8) 
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_k)
    # num, labels, stats, _ = cv2.connectedComponentsWithStats(binary,8)
    # clean = np.zeros_like(binary)
    # for i in range(1,num):
    #     if stats[i,cv2.CC_STAT_AREA] >= int(os.getenv("BOUNDARY_MIN_COMPONENT_AREA", 1)): 
    #         clean[labels==i] = 255
    # binary = clean
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_k)
    cv2.imwrite("debug_binary_v3.png", binary)
    # skel = skeletonize(binary>0)
    # skel = (skel*255).astype(np.uint8)
    # cv2.imwrite("debug_skel_v3.png", skel)
    skel=binary
    G = nx.Graph()
    h,w = skel.shape
    for y in range(h):
        for x in range(w):
            if skel[y,x]:
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        ny,nx2=y+dy,x+dx
                        if 0<=ny<h and 0<=nx2<w:
                            if skel[ny,nx2]:
                                wgt = gray[y,x]
                                G.add_edge((x,y),(nx2,ny),weight=wgt)
    return skel, G

def compute_paths(pairs =list, skel = np.ndarray, G = nx.Graph(), weighted = False, smooth=False)-> list:
    """
    This Function gives the list of paths between the given pairs of points by snapping them to the skeleton and finding the shortest path in the graph.

    Args:
        pairs (list): List of pairs of points, where each pair is a tuple of (p1, p2) coordinates.
        skel (np.ndarray): The skeletonized image.
        G (nx.Graph): The graph built from the skeleton.
        weighted (bool): Whether to use edge weights when computing shortest path. Defaults to False.
        smooth (bool): Whether to smooth the resulting path. Defaults to False.

    Returns:
        paths (list): List of paths, where each path is a list of (x, y) coordinates.

    Example:
        >>> paths = compute_paths([((10,10), (20,20)), ((30,30), (40,40))], skel, G, weighted=True, smooth=True)
        >>> print(type(paths))
        <class 'list'>
    """
    paths = []
    for (p1,p2) in pairs:
        try:
            s = snap_to_skeleton(p1, skel)
            e = snap_to_skeleton(p2, skel)
            path = nx.shortest_path(G,s,e,weight="weight" if weighted else None)
            if smooth:
                path = smooth_path(path, k=5)
            paths.append(path)
        except:
            print("Skipping:", p1, p2)
    return paths

def draw_paths(image_path = str, paths =list, color=None, final_image_path=str)-> np.ndarray:
    """
    This Function traces the line in the given path coordinates on the image.

    Args:
        image_path (str): Path to the input image file.
        paths (list): List of paths, where each path is a list of (x, y) coordinates.
        color (str or tuple, optional): 
            Color used to draw the path.
            
            - If a **string**, it must be one of the predefined color names 
              (e.g., "red", "green", "blue", "yellow", etc.).
            - If a **tuple**, it must be a BGR color tuple (e.g., (0,255,0)).
            - If **None**, a random color will be used.
            
            Defaults to None.
        
        final_image_path (str): Path to save the output image with the drawn path.

    Returns:
        out (np.ndarray): Image with the drawn centerline.

    Example:
        >>> final_img = draw_paths("input.jpg", [[(10,10), (20,20)], [(30,30), (40,40)]], color="red", final_image_path="output.jpg")
        >>> print(type(final_img))
        <class 'numpy.ndarray'>
    """
    if isinstance(color, str):
        color = get_color(color)
    if color is None:
        color = (
            random.randint(0,255),
            random.randint(0,255),
            random.randint(0,255)
        )
    out = cv2.imread(image_path)
    for path in paths:
        for (x,y) in path:
            cv2.circle(out,(x,y),
                       radius=int(os.getenv("BOUNDARY_DRAW_RADIUS", 2)),   # radius of circle /thickness of line
                       color=color,
                       thickness=-1)
    cv2.imwrite(final_image_path, out)
    return out

def trace_centerline_from_image(image_path =str, p1 =list, p2 =list, color=None, final_image_path=str)-> np.ndarray:
    """
    This Function traces the centerline between two points on an image by building a skeletonized graph and finding the shortest path. It then draws the path on the image and saves it.

    Args:
        image_path (str): Path to the input image file.
        p1 (list): Starting point (x, y) coordinates.
        p2 (list): Ending point (x, y) coordinates.
        color (str or tuple, optional): 
            Color used to draw the path.
            
            - If a **string**, it must be one of the predefined color names 
              (e.g., "red", "green", "blue", "yellow", etc.).
            - If a **tuple**, it must be a BGR color tuple (e.g., (0,255,0)).
            - If **None**, a random color will be used.
            
            Defaults to None.
        
        final_image_path (str): Path to save the output image with the drawn path.

    Returns:
        out_img (np.ndarray): Image with the drawn centerline.

    Example:
        >>> final_img = trace_centerline_from_image("input.jpg", (10, 10), (100, 100), color=(0,255,0), final_image_path="output.jpg")
        >>> print(type(final_img))
        <class 'numpy.ndarray'>
    """
    if isinstance(color, str):
        color = get_color(color)
    if color is None:
        color = (
            random.randint(0,255),
            random.randint(0,255),
            random.randint(0,255)
        )
    img = cv2.imread(image_path)
    out_img=cv2.imread(final_image_path)
    if img is None:
        raise ValueError("Could not load image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    binary = cv2.adaptiveThreshold(
        gray,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,5
    )
    thick_kernel = np.ones((3,3), np.uint8)
    binary = cv2.dilate(binary, thick_kernel, iterations=2)
    kernel = np.ones((3,3),np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    skel = skeletonize(binary>0)
    skel = (skel*255).astype(np.uint8)
    G = nx.Graph()
    h,w = skel.shape
    for y in range(h):
        for x in range(w):
            if skel[y,x]:
                for dy in [-1,0,1]:
                    for dx in [-1,0,1]:
                        ny,nx2=y+dy,x+dx
                        if 0<=ny<h and 0<=nx2<w:
                            if skel[ny,nx2]:
                                G.add_edge((x,y),(nx2,ny))
    s = snap_to_skeleton(p1, skel)
    e = snap_to_skeleton(p2, skel)
    path = nx.shortest_path(G, s, e)
    # path_length = compute_path_length(path)
    # path = smooth_path(path)
    for (x,y) in path:
        cv2.circle(out_img, (x,y), radius=4, color=color, thickness=-1)
    cv2.imwrite(final_image_path, out_img)
    return out_img

def draw_points_with_ids(image_path =str, points = list,output_path =str, dot_color=(255, 0, 0), number_color=(0, 0, 255)):
    """
    This Function Draws numbered points on the image.
    Args:
        image_path (str): Path to the image file.
        points (list): List of (x,y) coordinates for the points.
        output_path (str): Path to save the output image with drawn points.
    Returns:
        img: The image with drawn points.
    Example:
        >>> draw_points_with_ids("image.jpg", [(100,150), (200,250)], "output.jpg")
         This will draw two points on "image.jpg" at the specified coordinates and save the result as "output.jpg".
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image")
    for idx, (x, y) in enumerate(points):
        x = int(x)
        y = int(y)
        cv2.circle(img, (x, y), 4, dot_color, -1)
        cv2.putText(
            img,
            str(idx),
            (x + 6, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            number_color,
            2,
            cv2.LINE_AA
        )
    cv2.imwrite(output_path, img)
    return img

def main():
    img_path = r"C:\Users\pstanam.MRX\Projects Coding\Fence blueprint\Test_boundary\image1.jpg"
    yolo_coords_path = r"C:\Users\pstanam.MRX\Projects Coding\Fence blueprint\Test_boundary\image1_pred.txt"
    # drawn_img_path1 = r"C:\Users\pstanam.MRX\Projects Coding\Fence blueprint\Test_boundary\Caldwell Water Distribution System Base Drawing_page_1_drawn1.jpg"
    # drawn_img_path2 = r"C:\Users\pstanam.MRX\Projects Coding\Fence blueprint\Test_boundary\Caldwell Water Distribution System Base Drawing_page_1_drawn2.jpg"
    
    pixel_coords_path = yolo_normalized_to_pixels(yolo_coords_path, img_path)
    print("Pixel coordinates converted")
    points = []
    with open(pixel_coords_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = parts
            points.append((float(x), float(y)))
    print("Points extracted from pixel coordinates")
    points = np.array(points)
    edges = build_two_neighbor_graph(points)
    print("Two neighbor graph built")
    pairs = edges_to_coordinates(edges, points)
    print("Edge indices converted to coordinate pairs")
    skel1, G1 = Build_skeleton_and_graph_1(img_path)
    print("Skeleton and graph 1 built")
    skel2, G2 = Build_skeleton_and_graph_2(img_path)
    print("Skeleton and graph 2 built")
    skel3, G3 = Build_skeleton_and_graph_3(img_path)
    print("Skeleton and graph 3 built")
    drawn_img_path=img_path.replace(".jpg", f"_2FF.jpg")
    paths = compute_paths(pairs, skel2, G2, weighted=False, smooth=False)
    draw_paths(img_path, paths, color="green", final_image_path=drawn_img_path)
    for i in (1,2,3):                                                                 # only 2 False False working$!$
        for j in True,False:
            for k in True,False:
                paths = compute_paths(pairs, skel1 if i==1 else skel2 if i==2 else skel3, G1 if i==1 else G2 if i==2 else G3, weighted=j, smooth=k)
                print(f"Computed paths for skeleton {i}, weighted={j}, smooth={k}. Number of paths: {len(paths)}")
                drawn_img_path= img_path.replace(".jpg", f"_drawn_skel{i}_weighted{j}_smooth{k}.jpg")
                draw_paths(img_path, paths, color="green", final_image_path=drawn_img_path)
                print(f"Drawn paths for skeleton {i}, weighted={j}, smooth={k}. Saved to {drawn_img_path}")

    # paths1 = compute_paths(pairs, skel1, G1, weighted=False, smooth=False)
    # paths2 = compute_paths(pairs, skel2, G2, weighted=False, smooth=False)
    # drawn_img1 = draw_paths(img_path, paths1, color="green", final_image_path=drawn_img_path1)
    # drawn_img2 = draw_paths(img_path, paths2, color="green", final_image_path=drawn_img_path2)
    # draw_points_with_ids("output.jpg", points, "output_with_points.jpg")

if __name__ == "__main__":
    main()
