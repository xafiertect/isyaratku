"""Referensi kamus gestur starter & panduan latihan BISINDO untuk Mode Kamus."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GestureGuide:
    label: str
    category: str
    hands_needed: int
    emoji: str
    description: str
    tip: str


STARTER_GESTURES: list[GestureGuide] = [
    GestureGuide(
        label="HALO",
        category="Frasa Dasar",
        hands_needed=1,
        emoji="🖐️",
        description="Telapak tangan terbuka penuh, kelima jari lurus menghadap kamera.",
        tip="Renggangkan sedikit kelima jari agar terdeteksi dengan confidence tinggi.",
    ),
    GestureGuide(
        label="TERIMA KASIH",
        category="Frasa Dasar",
        hands_needed=2,
        emoji="🙌",
        description="Dua telapak tangan terbuka menghadap kamera secara bersamaan.",
        tip="Pastikan kedua tangan berada jelas di dalam frame kamera.",
    ),
    GestureGuide(
        label="BAIK",
        category="Frasa Dasar",
        hands_needed=1,
        emoji="👍",
        description="Jempol mengarah ke atas, empat jari lainnya mengepal rapat.",
        tip="Arahkan jempol tegak lurus ke atas agar tidak tertukar dengan huruf A.",
    ),
    GestureGuide(
        label="SAYA",
        category="Frasa Dasar",
        hands_needed=1,
        emoji="☝️",
        description="Hanya jari telunjuk yang lurus ke atas; jari lainnya menekuk.",
        tip="Jaga posisi jempol tetap menutup jari tengah.",
    ),
    GestureGuide(
        label="CINTA",
        category="Frasa Dasar",
        hands_needed=1,
        emoji="🤟",
        description="Jempol, telunjuk, dan kelingking terbuka; jari tengah & manis menekuk.",
        tip="Buka jempol ke samping dan luruskan telunjuk serta kelingking.",
    ),
    GestureGuide(
        label="OKE",
        category="Frasa Dasar",
        hands_needed=1,
        emoji="👌",
        description="Ujung jempol dan ujung telunjuk bertemu membentuk lingkaran, tiga jari lain lurus.",
        tip="Tempelkan ujung jempol & telunjuk jelas ke arah kamera.",
    ),
    GestureGuide(
        label="C",
        category="Abjad",
        hands_needed=1,
        emoji="🤏",
        description="Kelima jari melengkung membentuk huruf C (tanpa menempelkan ujung jari).",
        tip="Arahkan telapak agak serong 30–45° ke kamera (jangan murni menyamping) dengan cahaya cukup agar kelima jari terbaca.",
    ),
    GestureGuide(
        label="I",
        category="Abjad",
        hands_needed=1,
        emoji="🤙",
        description="Hanya jari kelingking lurus ke atas, jari lain (termasuk jempol) menutup.",
        tip="Pastikan jempol menekuk ke dalam agar tidak terbaca sebagai Y.",
    ),
    GestureGuide(
        label="L",
        category="Abjad",
        hands_needed=1,
        emoji="👆",
        description="Jempol mengarah ke samping dan telunjuk lurus ke atas membentuk huruf L.",
        tip="Buat sudut 90 derajat antara jempol dan telunjuk.",
    ),
    GestureGuide(
        label="O",
        category="Abjad",
        hands_needed=1,
        emoji="⭕",
        description="Semua ujung jari melengkung dan ujung jempol bertemu ujung telunjuk membentuk O.",
        tip="Tekuk jari tengah, manis, dan kelingking agar tidak terbaca sebagai OKE.",
    ),
    GestureGuide(
        label="V",
        category="Abjad",
        hands_needed=1,
        emoji="✌️",
        description="Jari telunjuk dan jari tengah lurus membentuk huruf V; jari lain menekuk.",
        tip="Renggangkan sedikit jarak antara jari telunjuk dan jari tengah.",
    ),
    GestureGuide(
        label="W",
        category="Abjad",
        hands_needed=1,
        emoji="🖖",
        description="Tiga jari (telunjuk, tengah, dan manis) lurus ke atas; jempol & kelingking menekuk.",
        tip="Pastikan kelingking benar-benar terlipat agar tidak terbaca sebagai HALO.",
    ),
    GestureGuide(
        label="Y",
        category="Abjad",
        hands_needed=1,
        emoji="🤙",
        description="Jempol dan kelingking terbuka lurus; tiga jari tengah mengepal.",
        tip="Rentangkan jempol ke samping dan kelingking menjauh.",
    ),
]
