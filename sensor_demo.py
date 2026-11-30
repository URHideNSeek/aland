"""Offline sensor demonstration: independent illustrative channels, not navigation or clearance."""
from PIL import Image, ImageOps, ImageDraw
from dataclasses import replace
from scenario import degrade, quality
import math

def observations(image, s, thermal=True, infrared=True, radar=False, lidar=True, lidar_max=100.0):
    out={}
    if s.visible:
        out["Downward visible"]=degrade(image,s)
    # These are explicitly spectral display proxies, not physical sensor measurements.
    gray=ImageOps.grayscale(image)
    if thermal:
        out["Thermal palette proxy"]=ImageOps.colorize(gray,"#21154c","#ffdb65")
    if infrared:
        out["IR grayscale proxy"]=ImageOps.autocontrast(gray)
    if radar:
        out["Radar status"]="Enabled; no physical return model available"
    else:
        out["Radar status"]="Disabled"
    distance=s.altitude_ft*.3048
    out["LiDAR nominal flat-ground distance (m)"]=round(distance,3) if lidar and distance<=lidar_max else None
    out["LiDAR status"]="Hypothetical flat-ground range" if lidar and distance<=lidar_max else ("Out of range" if lidar else "Disabled")
    return out
