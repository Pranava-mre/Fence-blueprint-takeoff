import math
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Blueprint Scale Calibrator", layout="wide")
st.title("Blueprint Scale Calibrator")

# File uploader - allow user to upload or use default
uploaded = st.file_uploader("Upload a blueprint image", type=["png", "jpg", "jpeg"])

if not uploaded:
    # Use default for testing
    default_path = r"C:\Users\pstanam.MRX\Projects Coding\Fence blueprint\Fence Takeoff Examples\IDI Rickenbacker Exchange Bldg 2_v2_export_1763042901286507800\Originals\BLDG_2_Layout_1762549132_page_1.jpg"
    try:
        # Open with high quality settings
        img = Image.open(default_path)
        # Don't convert unless necessary - preserve original format
        if img.mode not in ['RGB', 'RGBA']:
            img = img.convert("RGB")
    except:
        st.warning("Please upload an image to get started.")
        st.stop()
else:
    # Open uploaded image with high quality
    img = Image.open(uploaded)
    if img.mode not in ['RGB', 'RGBA']:
        img = img.convert("RGB")

w, h = img.size

# Display full resolution - no size limiting
# Add scrollable container with CSS
st.markdown("""
<style>
.scrollbox {
  width: 100%;
  height: 85vh;
  overflow: auto;
  border: 1px solid #e0e0e0;
  background: #ffffff;
}
.scrollbox > div {
  width: fit-content;
}
</style>
""", unsafe_allow_html=True)


st.markdown('<div class="scrollbox">', unsafe_allow_html=True)

canvas = st_canvas(
    fill_color="rgba(255, 0, 0, 0.0)",
    stroke_width=2,
    stroke_color="#ff0000",
    background_image=img,
    update_streamlit=True,
    height=h,
    width=w,
    drawing_mode="point",
    point_display_radius=5,
    key="canvas",
)

st.markdown("</div>", unsafe_allow_html=True)

objects = []
if canvas.json_data and "objects" in canvas.json_data:
    objects = canvas.json_data["objects"]

points = []
for obj in objects:
    if obj.get("type") == "circle":
        x = float(obj.get("left", 0.0))
        y = float(obj.get("top", 0.0))
        points.append((x, y))

# Only show input when 2 points are clicked
if len(points) >= 2:
    st.divider()
    col1, col2 = st.columns([1, 2])
    
    with col1:
        unit = st.selectbox("Unit", ["ft", "m", "in", "cm", "mm"], index=0)
    
    with col2:
        real_dist = st.number_input(
            f"Enter real distance between the 2 points ({unit})", 
            min_value=0.0, 
            value=0.0, 
            step=0.1
        )
    
    if real_dist > 0:
        # Calculate pixel distance
        (x1, y1), (x2, y2) = points[0], points[1]
        dx = x2 - x1
        dy = y2 - y1
        pixel_dist = math.sqrt(dx * dx + dy * dy)
        
        # Calculate scale
        unit_per_px = real_dist / pixel_dist
        px_per_unit = pixel_dist / real_dist
        
        st.divider()
        st.subheader("Results")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Pixel Distance", f"{pixel_dist:.2f} px")
            st.metric("Scale Factor", f"{unit_per_px:.6f} {unit}/px")
        with col_b:
            st.metric("Real Distance", f"{real_dist} {unit}")
            st.metric("Inverse Scale", f"{px_per_unit:.2f} px/{unit}")
        
        # Test calculator
        st.divider()
        test_px = st.number_input(
            "Convert pixel distance to real-world:", 
            min_value=0.0, 
            value=0.0, 
            step=10.0
        )
        if test_px > 0:
            real_equivalent = test_px * unit_per_px
            st.success(f"**{test_px:.2f} pixels = {real_equivalent:.4f} {unit}**")
