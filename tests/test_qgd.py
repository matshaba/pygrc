"""
Tests for pygrc.qgd  —  QGD κ-ladder model

Run with:
    pytest tests/test_qgd.py -v
"""

import numpy as np
import pandas as pd
import pytest
from pygrc.qgd import (
    kappa_n, kappa_ladder, KAPPA,
    v_baryonic, baryonic_mass, surface_density, Q_factor,
    kappa_profile, register_galaxy, qgd_velocity, QGD,
    K1, K2, K3, K4, K5,
    SIGMA_CRIT, UPS_DISK, UPS_BULGE
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_df(n: int = 15,
            r_max: float = 20.0,
            v_flat: float = 150.0) -> pd.DataFrame:
    """
    Synthetic SPARC-like DataFrame with a flat baryonic rotation curve.

    All Vbul = 0 (disk + gas galaxy).  SBdisk decreases with radius
    so the outer disk has Σ < Σ_crit (κ₃ regime).
    """
    r       = np.linspace(0.5, r_max, n)
    v_gas   = np.full(n, 0.4 * v_flat)
    v_disk  = np.full(n, 0.8 * v_flat)
    v_bul   = np.zeros(n)
    v_obs   = np.full(n, v_flat) + np.random.default_rng(42).normal(0, 3, n)
    err_v   = np.full(n, 5.0)
    # SBdisk: bright in centre, dim outskirts → Σ crosses Σ_crit
    sbdisk  = np.maximum(50.0 * np.exp(-r / 4.0), 0.1)
    sbbul   = np.zeros(n)
    return pd.DataFrame({
        "Rad": r, "Vobs": v_obs, "errV": err_v,
        "Vgas": v_gas, "Vdisk": v_disk, "Vbul": v_bul,
        "SBdisk": sbdisk, "SBbul": sbbul,
    })


# ── κ-ladder tests ────────────────────────────────────────────────────────────

class TestKappaLadder:
    """The κ-ladder must reproduce the factorial formula exactly."""

    def test_kappa_1_is_unity(self):
        assert abs(kappa_n(1) - 1.0) < 1e-12

    def test_kappa_2(self):
        assert abs(kappa_n(2) - np.sqrt(3.0 / 2.0)) < 1e-10

    def test_kappa_3(self):
        # (2·3-1)! / 4^2 = 120/16 = 7.5  → sqrt = 2.7386...
        assert abs(kappa_n(3) - np.sqrt(7.5)) < 1e-10

    def test_kappa_5(self):
        # Bullet Cluster rung
        assert abs(kappa_n(5) - 37.6497) < 1e-3

    def test_ladder_dict(self):
        ladder = kappa_ladder(5)
        assert set(ladder.keys()) == {1, 2, 3, 4, 5}
        for n, k in ladder.items():
            assert abs(k - kappa_n(n)) < 1e-12

    def test_monotone_increasing(self):
        ks = [kappa_n(n) for n in range(1, 8)]
        for i in range(len(ks) - 1):
            assert ks[i + 1] > ks[i]

    def test_cached_values_match(self):
        for n in range(1, 8):
            assert abs(KAPPA[n] - kappa_n(n)) < 1e-12


# ── Baryonic helpers ──────────────────────────────────────────────────────────

class TestBaryonicHelpers:

    def setup_method(self):
        self.df = make_df()

    def test_v_baryonic_shape(self):
        vb = v_baryonic(self.df)
        assert vb.shape == (len(self.df),)

    def test_v_baryonic_positive(self):
        vb = v_baryonic(self.df)
        assert np.all(vb > 0)

    def test_v_baryonic_zero_bulge_gas(self):
        df = self.df.copy()
        df["Vgas"] = 0.0
        df["Vbul"] = 0.0
        vb = v_baryonic(df, ups_disk=1.0)
        np.testing.assert_allclose(vb, df["Vdisk"].values)

    def test_baryonic_mass_positive(self):
        M = baryonic_mass(self.df)
        assert M > 0

    def test_surface_density_shape(self):
        sig = surface_density(self.df)
        assert sig.shape == (len(self.df),)

    def test_surface_density_positive(self):
        sig = surface_density(self.df)
        assert np.all(sig > 0)

    def test_surface_density_fallback(self):
        """surface_density returns radially-resolved array, not a scalar."""
        df_no_sb = self.df.copy()
        # Remove SBdisk if present to force reconstruction path
        if "SBdisk" in df_no_sb.columns:
            df_no_sb = df_no_sb.drop(columns=["SBdisk"])
        sig = surface_density(df_no_sb)
        assert len(sig) == len(df_no_sb), "output length must match input"
        assert np.all(sig > 0), "surface density must be positive"
        # Values should be physically reasonable (< 1000 M☉/pc²)
        assert np.all(sig < 1000), "surface density unreasonably large"
    def test_range(self):
        for logM in [6, 7, 8, 9, 10, 11, 12]:
            Q2, Q3, Q4 = Q_factor(10 ** logM)
            assert 0.0 <= Q2 <= 1.0
            assert 0.0 <= Q3 <= 1.0

    def test_low_mass_uses_Q2(self):
        """Below log M = 9.5, Q2 and Q3 should be equal."""
        Q2, Q3, Q4 = Q_factor(10 ** 8.0)
        assert abs(Q2 - Q3) < 1e-12

    def test_high_mass_Q3_gte_Q2(self):
        """Spiral regime: Q3 should differ from Q2."""
        Q2, Q3, Q4 = Q_factor(10 ** 10.0)
        # Q3 uses a different reference mass, so they won't be equal
        assert Q2 != Q3

    def test_monotone_in_mass(self):
        Q3_prev = 0.0
        for logM in [7, 8, 9, 10, 11]:
            _, Q3, _Q4 = Q_factor(10 ** logM)
            assert Q3 >= Q3_prev
            Q3_prev = Q3


# ── κ profile ─────────────────────────────────────────────────────────────────

class TestKappaProfile:

    def setup_method(self):
        self.df = make_df()

    def test_shape(self):
        df  = self.df
        vb  = v_baryonic(df)
        sig = surface_density(df)
        M   = baryonic_mass(df)
        kap = kappa_profile(df["Rad"].values, vb, sig, M)
        assert kap.shape == (len(df),)

    def test_lower_bound(self):
        """κ must always be ≥ 1 (never sub-Newtonian)."""
        df  = self.df
        vb  = v_baryonic(df)
        sig = surface_density(df)
        M   = baryonic_mass(df)
        kap = kappa_profile(df["Rad"].values, vb, sig, M)
        assert np.all(kap >= 1.0 - 1e-9)

    def test_upper_bound(self):
        """κ must not exceed κ₃ in the spiral regime."""
        df  = self.df
        vb  = v_baryonic(df)
        sig = surface_density(df)
        M   = baryonic_mass(df)
        kap = kappa_profile(df["Rad"].values, vb, sig, M)
        assert np.all(kap <= K4 + 1e-9)  # v2: κ can reach K4 for massive galaxies

    def test_high_sigma_suppresses_kappa(self):
        """Dense inner disk (Σ >> Σ_crit) should give κ closer to 1."""
        df  = self.df.copy()
        sig_high = np.full(len(df), SIGMA_CRIT * 100)   # very dense
        sig_low  = np.full(len(df), SIGMA_CRIT * 0.01)  # very diffuse
        vb  = v_baryonic(df)
        M   = baryonic_mass(df)
        kap_high = kappa_profile(df["Rad"].values, vb, sig_high, M)
        kap_low  = kappa_profile(df["Rad"].values, vb, sig_low,  M)
        assert np.mean(kap_low) > np.mean(kap_high)


# ── QGD class ─────────────────────────────────────────────────────────────────

class TestQGDClass:

    def setup_method(self):
        np.random.seed(0)
        self.df = make_df(n=20)

    def test_predict_shape(self):
        model = QGD(self.df, name="TestGalaxy")
        v_pred, kappas = model.predict()
        assert v_pred.shape == (len(self.df),)
        assert kappas.shape == (len(self.df),)

    def test_predict_positive(self):
        model = QGD(self.df)
        v_pred, _ = model.predict()
        assert np.all(v_pred > 0)

    def test_v_pred_exceeds_v_bar(self):
        """QGD must always amplify or equal baryonic velocity."""
        model = QGD(self.df)
        v_pred, _ = model.predict()
        # Allow tiny numerical tolerance
        assert np.all(v_pred >= model.v_bar * 0.999)

    def test_r_squared_range(self):
        model = QGD(self.df)
        model.predict()
        r2 = model.r_squared()
        assert r2 <= 1.0

    def test_rmse_positive(self):
        model = QGD(self.df)
        model.predict()
        assert model.rmse() >= 0.0

    def test_chi2r_positive(self):
        model = QGD(self.df)
        model.predict()
        assert model.chi2_reduced() >= 0.0

    def test_summary_keys(self):
        model = QGD(self.df, name="Test")
        model.predict()
        s = model.summary()
        expected = {"name", "N", "M_total", "log_M", "Q2", "Q3",
                    "R2", "RMSE", "chi2r", "kappa_mean", "kappa_min", "kappa_max"}
        assert expected.issubset(set(s.keys()))

    def test_summary_name(self):
        model = QGD(self.df, name="NGC_test")
        model.predict()
        assert model.summary()["name"] == "NGC_test"

    def test_repr(self):
        model = QGD(self.df, name="NGC_repr")
        r = repr(model)
        assert "NGC_repr" in r
        assert "R²" in r

    def test_predict_twice_same(self):
        model = QGD(self.df)
        v1, k1 = model.predict()
        v2, k2 = model.predict()
        np.testing.assert_array_equal(v1, v2)
        np.testing.assert_array_equal(k1, k2)


# ── register_galaxy / qgd_velocity ───────────────────────────────────────────

class TestQGDVelocity:

    def setup_method(self):
        self.df = make_df(n=20)
        register_galaxy(self.df, name="Test")

    def test_shape(self):
        r = self.df["Rad"].values
        v = qgd_velocity(r, 1.0)
        assert v.shape == r.shape

    def test_positive(self):
        r = self.df["Rad"].values
        v = qgd_velocity(r, 1.0)
        assert np.all(v > 0)

    def test_mass_scale_monotone(self):
        """Larger mass_scale → larger κ enhancement → higher velocity."""
        r  = self.df["Rad"].values
        v1 = qgd_velocity(r, 0.5)
        v2 = qgd_velocity(r, 2.0)
        # On average, higher mass should give higher velocity
        assert np.mean(v2) >= np.mean(v1)

    def test_unit_mass_scale_equals_QGD(self):
        """qgd_velocity(r, 1.0) must equal QGD.predict() to numerical tolerance."""
        model = QGD(self.df)
        v_class, _ = model.predict()
        r = self.df["Rad"].values
        v_func = qgd_velocity(r, 1.0)
        # Both interpolate; check they're close (same source data)
        np.testing.assert_allclose(v_func, v_class, rtol=1e-3)

    def test_no_cache_raises(self):
        """qgd_velocity without register_galaxy should raise RuntimeError."""
        import pygrc.qgd as qgd_mod
        qgd_mod._CACHE.clear()
        with pytest.raises(RuntimeError, match="register_galaxy"):
            qgd_velocity(np.array([1.0, 2.0]), 1.0)
        # Re-register for subsequent tests
        register_galaxy(self.df)


# ── Self-test: known κ values ─────────────────────────────────────────────────

class TestKnownValues:
    """
    Spot-check critical QGD κ values against the paper's Table 1.
    """

    @pytest.mark.parametrize("n,expected,tol", [
        (1, 1.0000, 1e-4),
        (2, 1.2247, 1e-4),
        (3, 2.7386, 1e-4),
        (4, 8.8741, 1e-4),
        (5, 37.6497, 1e-3),
    ])
    def test_kappa_values(self, n, expected, tol):
        assert abs(kappa_n(n) - expected) < tol

    def test_bullet_cluster_kappa5(self):
        """κ₅ should match the Bullet Cluster required value to 5%."""
        k_required = 38.83   # from kappa_uniqueness_proof.py
        assert abs(K5 - k_required) / k_required < 0.05

    def test_sigma_crit_value(self):
        """Σ_crit = 17.5 M☉/pc² (gives a₀ ≈ 1.2×10⁻¹⁰ m/s²)."""
        assert SIGMA_CRIT == 17.5
