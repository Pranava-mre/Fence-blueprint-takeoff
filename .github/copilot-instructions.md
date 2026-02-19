# AI Coding Instructions for Fence Blueprint Automation

## Project Overview
**Fence Blueprint Automation** is a computer vision project that processes architectural/site layout blueprints to identify, highlight, and measure fence features. The system inputs PDF/JPG blueprints and outputs annotated images with fence measurements and extracted features.

**Core Objective**: Automate fence takeoff (quantity estimation) from site layout documents by detecting fence patterns and calculating lengths using pixel-to-real-world scaling.

## Architecture & Data Flow

### Pipeline Stages (from README.md)
1. **Document Segmentation**: Separate blueprint image area from text/labels
2. **Fence Detection**: Identify fence markers in the image (primary focus of current work)
3. **Measurement**: Calculate fence length from pixel values
4. **Scale Extraction**: Extract and apply scale factor from document details
5. **Feature Extraction**: Identify and highlight additional symbols (gates, corners, etc.)

### Current Implementation Focus
The notebook `experiment1.ipynb` implements **Stage 2 (Fence Detection)** using template matching:
- **Process**: Creates a circular kernel template → performs `cv2.matchTemplate()` → groups detections → outputs annotated blueprints
- **Key functions in `sample.py`**:
  - `circle_kernel(length)`: Generates circular pattern kernel (represents fence marker shape)
  - `group_points(points, threshold)`: Clusters nearby detections to reduce duplicates
  - `process_groups()`: Filters groups and computes centroids for final markers

## Critical Workflows & Commands

### Development Environment
```bash
# Python notebook: experiment1.ipynb
# Run cells sequentially to test pipeline stages
# Kernel module creates visual templates stored in fence_2/
```

### Input/Output Paths
- **Input blueprints**: `S:\users\Pranava\Fence Takeoff Examples\*\Originals\*.jpg`
- **Template kernel**: Generated dynamically (`kernel_image.png`)
- **Output images**: Saved to `fence_2/` directory
  - `fence_2_binary.png` - Thresholded blueprint
  - `matches_marked.png` - Blueprint with detected markers
  - `bounding_boxes.csv` - Centroids exported for downstream processing

### Key Tuning Parameters
- **Threshold (template matching)**: Currently `0.7` in cell 4 - controls match sensitivity
- **Group threshold**: `(h+w)//4` - distance for clustering nearby detections
- **Kernel size**: `13` (circle diameter) - adjust based on fence marker size in blueprint

## Code Patterns & Conventions

### Image Processing Pipeline
All image operations follow this pattern:
1. **Read** with `cv2.imread(path)` → Check for `None` (file not found)
2. **Color conversion**: BGR → Grayscale with `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`
3. **Thresholding**: Always use `cv2.THRESH_BINARY + cv2.THRESH_OTSU` for automatic threshold
4. **Save intermediate results** to `fence_2/` directory for debugging
5. **Export data**: Use pandas DataFrame → CSV for downstream tools

### Detection Grouping Pattern
```python
# Mark centroids from template matching results
marks = [(pt_x + w//2, pt_y + h//2) for pt_y, pt_x in zip(loc[0], loc[1])]
groups, centroids, avg_len = process_groups(marks, threshold=(h+w)//4)

# Draw rectangles from centroids
for pt_x, pt_y in centroids:
    top_left = (int(pt_x - w/2), int(pt_y - h/2))
    bottom_right = (int(pt_x + w/2), int(pt_y + h/2))
    cv2.rectangle(image, top_left, bottom_right, (0,0,255), 1)
```

## Integration Points & Dependencies

### External Libraries
- **OpenCV** (`cv2`): Core image processing (template matching, filtering, I/O)
- **NumPy** (`np`): Array operations, kernel creation
- **Pandas**: Exporting detection results to CSV
- **SciPy**: Available but currently underutilized (future for geometric analysis)

### Data Dependencies
- Blueprints must be 8-bit grayscale-convertible images (JPG format from PDF exports)
- Scale information embedded in document details (not yet extracted - Stage 4 pending)

## Testing & Validation Approach

### Current Validation Method
- **Visual inspection**: Examine intermediate outputs (`matches_marked.png`)
- **Output validation**: Check `bounding_boxes.csv` for reasonable centroid count and coordinates
- **Threshold tuning**: Adjust `threshold = 0.7` and kernel size `13` based on false positives/negatives

### Example Dataset
Project includes 10 real site layouts in `S:\users\Pranava\Fence Takeoff Examples\` with multiple sheets per site:
- Site layouts, fence details, gate details, and dumpster enclosures
- Each has PDF + JPG page exports for testing different scales and complexities

## Common Pitfalls & Debugging Tips

1. **Incorrect file paths**: Always use raw strings (`r"path"`) or forward slashes to avoid escape sequence issues
2. **Kernel size mismatch**: If no detections found, kernel size may not match actual fence marker dimensions - inspect with `cv2.imwrite("kernel_image.png", (K*255).astype('uint8'))`
3. **Over-clustering**: Threshold too large groups unrelated detections - reduce `(h+w)//4` parameter
4. **Empty output mask**: Bug in current code - mask initialized but never populated; detection rectangles drawn directly on image instead
5. **Scale factor missing**: Current implementation operates in pixel space - real-world lengths require scale extraction (Stage 4)

## Next Development Priorities

1. **Fix mask population** in template matching code (currently unused)
2. **Implement Stage 4**: Scale factor extraction from document details
3. **Implement Stage 5**: Symbol classification (gates, corners, posts) using additional templates
4. **Edge case handling**: Multi-page documents, rotated blueprints, varying print qualities
5. **Performance optimization**: Current serial processing; could parallelize across multiple blueprints

## File Reference Guide

| File | Purpose |
|------|---------|
| `experiment1.ipynb` | Main notebook with all pipeline stages (iterative development) |
| `sample.py` | Refactored production-ready version of template matching |
| `fence_2/bounding_boxes.csv` | Exported centroids for each detected fence marker |
| `Fence Takeoff Examples/` | Test dataset with 10 real projects, each with multiple sheet types |
