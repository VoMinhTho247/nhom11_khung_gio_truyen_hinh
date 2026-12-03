"""Lop co so cua chuong trinh: cac ngoai le rieng va lop ghi nhan ket qua mot giai doan."""


# ---------------------------------------------------------------- ngoai le rieng
class LoiCauHinh(Exception):
    """cau_hinh.yaml sai hoac thieu khoa."""


class LoiDuLieu(Exception):
    """Goc cua moi loi lien quan den du lieu. chay.py chi can bat lop nay la du."""


class LoiNguon(LoiDuLieu):
    """Khong doc duoc mot nguon: tep khong ton tai, JSON hong, bang tra co khoa trung..."""


class ThieuCotError(LoiDuLieu):
    """Nguon thieu mot hoac nhieu cot bat buoc."""


class LoiGhepBang(LoiDuLieu):
    """Khong ghep duoc cac bang, vi du khoa ghep bi trung o bang ben phai."""


# ---------------------------------------------------------------- ket qua mot giai doan
class KetQuaGiaiDoan:
    """Bien lai cua mot giai doan: bao nhieu dong vao, bao nhieu dong ra, vi sao dong bi loai.

    Vi du: KetQuaGiaiDoan("nap_co_ban_imdb", 100, 60, {"khong_thuoc_loai_giu": 40})
    """

    def __init__(self, ten_giai_doan: str, so_dong_vao: int, so_dong_ra: int,
                 ly_do_loai: dict[str, int] | None = None):
        if so_dong_vao < 0 or so_dong_ra < 0:
            raise LoiDuLieu(f"So dong khong the am: vao={so_dong_vao}, ra={so_dong_ra}")
        self.ten_giai_doan = ten_giai_doan
        self.so_dong_vao = so_dong_vao
        self.so_dong_ra = so_dong_ra
        self.ly_do_loai = dict(ly_do_loai or {})

    @property
    def so_dong_bi_loai(self) -> int:
        """So dong da bi loai trong giai doan nay (vao tru ra)."""
        return self.so_dong_vao - self.so_dong_ra

    def tu_dict(self) -> dict:
        """Dang tu dien, de chay.py ghi vao tom_tat.json va nhat_ky.log."""
        return {"giai_doan": self.ten_giai_doan, "so_dong_vao": self.so_dong_vao,
                "so_dong_ra": self.so_dong_ra, "so_dong_bi_loai": self.so_dong_bi_loai,
                "ly_do_loai": self.ly_do_loai}

    def __repr__(self) -> str:
        return (f"KetQuaGiaiDoan({self.ten_giai_doan!r}: vao={self.so_dong_vao}, "
                f"ra={self.so_dong_ra}, bi_loai={self.so_dong_bi_loai})")
