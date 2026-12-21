"""Board.info() refuses a card that reads all ones (BAR not decoded after a PCIe fault)."""
import pytest

from opentpu.host.board import Board, CardNotResponding


class _Dead:
    def reg_read_many(self, offs):
        return [0xFFFFFFFF] * len(offs)

    def reg_read(self, off):
        return 0xFFFFFFFF


def test_info_refuses_all_ones():
    b = Board.__new__(Board)
    b.t = _Dead()
    with pytest.raises(CardNotResponding):
        b.info()
