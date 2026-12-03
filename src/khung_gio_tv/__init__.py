"""Goi khung_gio_tv: phan tich khung gio truyen hinh an khach.

Xuat sau ham cong khai (de bai muc 5.2). Moi thanh vien them dong import cua minh khi viet xong:
    TV2: from .lam_sach import lam_sach, thong_ke_lam_sach
    TV3: from .phan_tich import tong_hop, tra_loi_cau_hoi
         from .bieu_do import ve_bieu_do
va them ten ham vao __all__.
"""
from .nap import nap_du_lieu

__all__ = ["nap_du_lieu"]
