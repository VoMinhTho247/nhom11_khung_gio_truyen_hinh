"""Diem vao duy nhat cua chuong trinh.

Vi du:
    python chay.py --giai-doan tat-ca --cau-hinh cau_hinh.yaml
    python chay.py --giai-doan nap
Cac giai doan: nap, lam-sach, phan-tich, bieu-do, tat-ca. Chay tu thu muc goc cua kho.
"""
import argparse
import importlib
import inspect
import json
import logging
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from khung_gio_tv.cau_hinh import CauHinh  # noqa: E402
from khung_gio_tv.lop_co_so import LoiCauHinh, LoiDuLieu, LoiNguon  # noqa: E402
from khung_gio_tv.nap import (BoGhepBang, BoNapCoBanImdb, BoNapDiemImdb,  # noqa: E402
                              BoNapLoaiMang, BoNapTvmaze)

# Chua cau hinh nhat ky thi bo qua thong bao, tranh in trung voi dong [loi] cua main().
logging.getLogger("chay").addHandler(logging.NullHandler())

CAC_GIAI_DOAN = ("nap", "lam-sach", "phan-tich", "bieu-do")
TEN_TEP_DA_GHEP = "da_ghep.pkl"      # ket qua giai doan nap, nam trong thu muc trung gian
TEN_TEP_DA_SACH = "bang_sach.pkl"    # ket qua giai doan lam-sach, nam trong thu muc da xu ly


def chuyen_sang_json(gia_tri):
    """Doi cac kieu NumPy, Path, ngay gio sang kieu json ghi duoc."""
    if hasattr(gia_tri, "item"):
        return gia_tri.item()
    if isinstance(gia_tri, Path):
        return gia_tri.as_posix()
    return str(gia_tri)


def thiet_lap_nhat_ky(duong_dan_nhat_ky: Path, muc: str) -> logging.Logger:
    """Ghi nhat ky vao tep (ghi de moi lan chay, vi day la nhat ky lan chay gan nhat)."""
    duong_dan_nhat_ky.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=duong_dan_nhat_ky, filemode="w", encoding="utf-8", level=muc, force=True,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger("chay")


class DieuPhoi:
    """Chay tung giai doan, ghi nhat ky va xuat ket_qua/tom_tat.json."""

    def __init__(self, cau_hinh: CauHinh):
        self.cau_hinh = cau_hinh
        self.nhat_ky = logging.getLogger("chay")
        self.bang: pd.DataFrame | None = None   # bang dang xu ly (giu trong bo nho giua cac giai doan)
        self.bat_dau = time.perf_counter()
        self.tom_tat = self._doc_tom_tat_cu()

    # ------------------------------------------------------------ dieu phoi chung
    def chay(self, giai_doan: str) -> None:
        random.seed(self.cau_hinh.seed)
        np.random.seed(self.cau_hinh.seed)
        cac_buoc = CAC_GIAI_DOAN if giai_doan == "tat-ca" else (giai_doan,)
        for ten in cac_buoc:
            self.nhat_ky.info("bat dau giai doan %s", ten)
            getattr(self, "_giai_doan_" + ten.replace("-", "_"))()
            self._ghi_tom_tat()
            self.nhat_ky.info("xong giai doan %s", ten)
            print(f"[xong] {ten}")

    # ------------------------------------------------------------ cac giai doan
    def _giai_doan_nap(self) -> None:
        ch = self.cau_hinh
        doi_ten = ch.doi_ten_cot
        bo_ghep = BoGhepBang(
            BoNapTvmaze(ch.duong_dan("tvmaze"), doi_ten["tvmaze"]),
            BoNapCoBanImdb(ch.duong_dan("imdb_co_ban"), ch.loai_tieu_de, ch.kich_thuoc_khoi,
                           doi_ten["imdb_co_ban"]),
            BoNapDiemImdb(ch.duong_dan("imdb_diem"), doi_ten["imdb_diem"]),
            BoNapLoaiMang(ch.duong_dan("loai_mang")))
        self.bang = bo_ghep.ghep()
        for bo_nap in (bo_ghep.bo_tvmaze, bo_ghep.bo_co_ban, bo_ghep.bo_diem, bo_ghep.bo_loai_mang):
            self.nhat_ky.info("%r -> %r", bo_nap, bo_nap.ket_qua)
        self.nhat_ky.info("ghep bang: %s", bo_ghep.thong_ke)
        self.tom_tat["so_dong_tho"] = len(self.bang)
        self._luu(self.bang, ch.duong_dan("thu_muc_trung_gian") / TEN_TEP_DA_GHEP)

    def _giai_doan_lam_sach(self) -> None:
        lam_sach = self._lay_ham("lam_sach", "lam_sach")
        thong_ke_lam_sach = self._lay_ham("lam_sach", "thong_ke_lam_sach")
        truoc = self._bang_dau_vao("thu_muc_trung_gian", TEN_TEP_DA_GHEP, "nap")
        sau = self._goi(lam_sach, truoc)
        thong_ke = self._goi(thong_ke_lam_sach, truoc, sau)
        self.nhat_ky.info("lam sach: %d -> %d dong; thong ke %s", len(truoc), len(sau), thong_ke)
        self.tom_tat["so_dong_sach"] = len(sau)
        self.tom_tat["thong_ke_lam_sach"] = thong_ke
        self.bang = sau
        self._luu(sau, self.cau_hinh.duong_dan("thu_muc_da_xu_ly") / TEN_TEP_DA_SACH)

    def _giai_doan_phan_tich(self) -> None:
        tra_loi_cau_hoi = self._lay_ham("phan_tich", "tra_loi_cau_hoi")
        sach = self._bang_dau_vao("thu_muc_da_xu_ly", TEN_TEP_DA_SACH, "lam-sach")
        tao_cac_bang = self._lay_ham("phan_tich", "tao_cac_bang")
        ket_qua = self._goi(tra_loi_cau_hoi, sach)
        self.nhat_ky.info("phan tich: cac khoa ket qua %s", list(ket_qua))
        self.tom_tat["ket_qua"] = ket_qua
        thu_muc_bang = self.cau_hinh.duong_dan("thu_muc_bang")
        thu_muc_bang.mkdir(parents=True, exist_ok=True)
        for ten, bang in self._goi(tao_cac_bang, sach).items():
            bang.to_csv(thu_muc_bang / f"{ten}.csv", index=False, encoding="utf-8")
            self.nhat_ky.info("bang %s: %d dong", ten, len(bang))

    def _giai_doan_bieu_do(self) -> None:
        ve_bieu_do = self._lay_ham("bieu_do", "ve_bieu_do")
        sach = self._bang_dau_vao("thu_muc_da_xu_ly", TEN_TEP_DA_SACH, "lam-sach")
        thu_muc_hinh = self.cau_hinh.duong_dan("thu_muc_hinh")
        thu_muc_hinh.mkdir(parents=True, exist_ok=True)
        cac_hinh = self._goi(ve_bieu_do, sach, thu_muc_hinh)
        self.nhat_ky.info("bieu do: %d hinh", len(cac_hinh))
        self.tom_tat["hinh"] = [Path(h).as_posix() for h in cac_hinh]

    # ------------------------------------------------------------ ham ho tro
    def _goi(self, ham, *doi_so):
        """Goi ham; truyen them cau_hinh=... chi khi ham khai bao tham so ten cau_hinh."""
        if "cau_hinh" in inspect.signature(ham).parameters:
            return ham(*doi_so, cau_hinh=self.cau_hinh)
        return ham(*doi_so)

    @staticmethod
    def _lay_ham(ten_mo_dun: str, ten_ham: str):
        """Lay ham cong khai tu mot mo-dun; bao loi ro rang neu thanh vien chua viet xong."""
        try:
            mo_dun = importlib.import_module(f"khung_gio_tv.{ten_mo_dun}")
        except ImportError as loi:
            raise LoiDuLieu(f"khung_gio_tv/{ten_mo_dun}.py khong nap duoc: {loi}") from loi
        ham = getattr(mo_dun, ten_ham, None)
        if ham is None:
            raise LoiDuLieu(f"Chua cai dat: khung_gio_tv/{ten_mo_dun}.py thieu ham {ten_ham}()")
        return ham

    def _bang_dau_vao(self, khoa_thu_muc: str, ten_tep: str, giai_doan_truoc: str) -> pd.DataFrame:
        """Lay bang tu bo nho neu vua chay giai doan truoc, khong thi doc tep da luu."""
        if self.bang is not None:
            return self.bang
        tep = self.cau_hinh.duong_dan(khoa_thu_muc) / ten_tep
        if not tep.is_file():
            raise LoiNguon(f"Chua co {tep.as_posix()}: hay chay giai doan {giai_doan_truoc} truoc")
        return pd.read_pickle(tep)

    @staticmethod
    def _luu(bang: pd.DataFrame, tep: Path) -> None:
        tep.parent.mkdir(parents=True, exist_ok=True)
        bang.to_pickle(tep)

    def _doc_tom_tat_cu(self) -> dict:
        """Giu lai ket qua cua cac giai doan da chay truoc do (khi chay rieng tung giai doan)."""
        tep = self.cau_hinh.duong_dan("tom_tat")
        if tep.is_file():
            try:
                return json.loads(tep.read_text(encoding="utf-8"))
            except ValueError:
                self.nhat_ky.warning("tom_tat.json cu bi hong, tao lai tu dau")
        return {}

    def _ghi_tom_tat(self) -> None:
        """Ghi ket_qua/tom_tat.json voi cac khoa cap ngoai cua de bai (muc 5.4)."""
        ch = self.cau_hinh
        thu_muc_bang = ch.duong_dan("thu_muc_bang")
        self.tom_tat.update({
            "nhom": ch.nhom,
            "thanh_vien": ch.thanh_vien,
            "cau_hoi": ch.cau_hoi,
            "nguon_du_lieu": ch.nguon_du_lieu,
            "bang": sorted(p.as_posix() for p in thu_muc_bang.glob("*.csv")),
            "seed": ch.seed,
            "phien_ban_python": platform.python_version(),
            "thoi_gian_chay_giay": round(time.perf_counter() - self.bat_dau, 1),
        })
        tep = ch.duong_dan("tom_tat")
        tep.parent.mkdir(parents=True, exist_ok=True)
        tep.write_text(json.dumps(self.tom_tat, ensure_ascii=False, indent=2,
                                  default=chuyen_sang_json), encoding="utf-8")


def doc_tham_so(argv=None) -> argparse.Namespace:
    bo_doc = argparse.ArgumentParser(description="Phan tich khung gio truyen hinh an khach")
    bo_doc.add_argument("--giai-doan", choices=[*CAC_GIAI_DOAN, "tat-ca"], default="tat-ca",
                        help="giai doan can chay (mac dinh: tat-ca)")
    bo_doc.add_argument("--cau-hinh", default="cau_hinh.yaml",
                        help="duong dan tep cau hinh (mac dinh: cau_hinh.yaml)")
    return bo_doc.parse_args(argv)


def main(argv=None) -> int:
    """Chay chuong trinh. Tra ve 0 neu thanh cong, khac 0 neu co loi (khong in truy vet)."""
    tham_so = doc_tham_so(argv)
    try:
        cau_hinh = CauHinh.tu_tep(tham_so.cau_hinh)
        thiet_lap_nhat_ky(cau_hinh.duong_dan("nhat_ky"), cau_hinh.muc_nhat_ky)
        DieuPhoi(cau_hinh).chay(tham_so.giai_doan)
    except (LoiCauHinh, LoiDuLieu) as loi:
        logging.getLogger("chay").error("%s: %s", type(loi).__name__, loi)
        print(f"[loi] {type(loi).__name__}: {loi}", file=sys.stderr)
        return 1
    except Exception as loi:  # loi khong luong truoc: van khong de truy vet tran ra man hinh
        logging.getLogger("chay").exception("Loi khong du kien")
        print(f"[loi] Loi khong du kien ({type(loi).__name__}: {loi}). "
              "Xem chi tiet trong nhat ky.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
