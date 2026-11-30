"""Offline image-quality sensitivity model. No aircraft control or landing clearance."""
from dataclasses import dataclass, asdict
from PIL import Image, ImageEnhance, ImageFilter
import math

@dataclass(frozen=True)
class Scenario:
    environment: str = "Suburban"
    lighting: str = "Day"
    visibility_m: int = 10000
    rain: str = "None"
    snow: str = "None"
    wet_window: bool = False
    camera_width: int = 1280
    fov_deg: int = 70
    altitude_ft: int = 1000
    map_available: bool = False
    visible: bool = True
    overcast: bool = False
    ground_snow: bool = False

def quality(s):
    levels = {"None":0., "Low":.25, "Medium":.6, "High":1.}
    light = {"Day":1., "Dusk":.65, "Night lit":.35, "Night unlit":.08}[s.lighting]
    return light * (.75 if s.overcast else 1.) * math.exp(-s.altitude_ft*.3048/max(1,s.visibility_m)) * (1-.55*levels[s.rain]) * (1-.7*levels[s.snow]) * (.65 if s.wet_window else 1.) if s.visible else 0.

def footprint(s):
    return 2*s.altitude_ft*.3048*math.tan(math.radians(s.fov_deg/2))

def degrade(image,s):
    """Illustrative image degradation, not a calibrated optical model."""
    im=image.convert("RGB")
    if not s.visible:
        return Image.new("RGB",im.size)
    q=quality(s)
    if s.ground_snow:
        im=Image.blend(im,Image.new("RGB",im.size,"#e8edf2"),.45)
    w=min(im.width,s.camera_width)
    im=im.resize((w,max(1,round(im.height*w/im.width))))
    im=ImageEnhance.Brightness(im).enhance(.15+.85*q)
    im=ImageEnhance.Contrast(im).enhance(.25+.75*q)
    return im.filter(ImageFilter.GaussianBlur((1-q)*2)).resize(image.size)

def assumptions(s):
    return dict(asdict(s), quality_index=quality(s), ideal_nadir_width_m=footprint(s),
                ideal_sampling_m_per_pixel=footprint(s)/s.camera_width,
                warning="Hypothetical flat-ground footprint; not measured image scale or safety probability.")
