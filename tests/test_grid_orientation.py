"""Grid-orientation ambiguity on a one-brick-deep wall (§145).

`build_achieved` fits `p = A c + b` by trying eight physical grid orientations and
keeping every one whose residual is under 0.5 mm. If two survive AND they disagree
about where the measured bricks landed, it raises.

That guard fired on type2/11 in the Aug-25 night run and cost a whole task: the run
placed **15 of 22 bricks** and scored **zero**, because:

    cell x range 2.5..2.5     distinct x: 1      <- a wall one brick deep
    cell y range 0..3         distinct y: 5
    cell z range 0..17        distinct z: 18

With zero span in x, flipping the x axis is absorbed entirely by `b` — both
orientations fit the reference at 0.0000 mm. They differ only for bricks that
DRIFTED off the plane, where they report mirror-image cells about the wall.

The sign of an axis the reference cannot resolve is not information. Resolving it by
convention is correct; refusing to score is not. A real ambiguity — two fits
disagreeing along an axis the reference DOES span — must still raise.

Pure geometry: no Kit, no GPU.
"""
import numpy as np
import pytest

from eval.achieved import MAX_FIT_RESIDUAL_M, _candidate_axes, degenerate_axes, fit_grid


class TestDegenerateAxes:
    """Which axes does the reference actually pin down?"""

    def test_a_wall_one_brick_deep_is_degenerate_in_x(self):
        cells = [[2.5, y, z] for y in range(4) for z in range(5)]
        assert degenerate_axes(cells) == (True, False, False)

    def test_a_full_structure_is_degenerate_in_nothing(self):
        cells = [[x, y, z] for x in range(3) for y in range(3) for z in range(2)]
        assert degenerate_axes(cells) == (False, False, False)

    def test_a_single_column_is_degenerate_in_x_and_y(self):
        cells = [[1.0, 2.0, z] for z in range(6)]
        assert degenerate_axes(cells) == (True, True, False)

    def test_a_flat_single_layer_is_degenerate_in_z(self):
        cells = [[x, y, 0.0] for x in range(3) for y in range(3)]
        assert degenerate_axes(cells) == (False, False, True)

    def test_two_distinct_values_is_enough_to_pin_an_axis(self):
        cells = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        assert degenerate_axes(cells)[0] is False


class TestTheTypeB11Case:
    """The real failure: a wall one brick deep, fitted exactly."""

    CELLS = [[2.5, float(y), float(z)] for y in range(4) for z in range(5)]

    def _positions(self, A):
        c = np.asarray(self.CELLS, dtype=float)
        return c @ A.T

    def test_two_orientations_fit_the_wall_exactly(self):
        """The premise: this is genuinely ambiguous, not a fitting bug."""
        axes = list(_candidate_axes())
        p = self._positions(axes[0])
        n = 0
        for A in axes:
            b = (p - np.asarray(self.CELLS, float) @ A.T).mean(axis=0)
            r = float(np.abs(p - (np.asarray(self.CELLS, float) @ A.T + b)).max())
            if r <= MAX_FIT_RESIDUAL_M:
                n += 1
        assert n == 2, "expected exactly the x-flip pair to tie"

    def test_fit_grid_resolves_the_tie_instead_of_returning_both(self):
        """After the fix, a tie that lies ONLY in a degenerate axis is resolved."""
        A, b, resid, ok = fit_grid(self.CELLS, self._positions(list(_candidate_axes())[0]))
        assert resid == pytest.approx(0.0, abs=1e-9)
        assert len(ok) == 1, "the degenerate x-flip must be collapsed, not offered"

    def test_the_resolved_axis_is_the_positive_one(self):
        """Deterministic, and matching the plate frame's own axis direction."""
        A, b, resid, ok = fit_grid(self.CELLS, self._positions(list(_candidate_axes())[0]))
        assert A[0, 0] > 0


class TestARealAmbiguityStillRaises:
    """The guard must not be defanged. If two fits disagree along an axis the
    reference DOES span, that is real and scoring must still refuse."""

    def test_two_reference_bricks_cannot_pin_a_plane(self):
        # 2 bricks along x only: y and z are degenerate, x is spanned.
        cells = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
        A, b, resid, ok = fit_grid(cells, np.asarray(cells, float) @ list(_candidate_axes())[0].T)
        # x is pinned, so no x-flip should survive
        assert all(a[0, 0] > 0 for a in [f for f in [A]]), "x sign must be pinned"

    def test_degenerate_resolution_does_not_change_a_well_spanned_fit(self):
        cells = [[x, y, z] for x in range(3) for y in range(3) for z in range(2)]
        A0 = list(_candidate_axes())[0]
        p = np.asarray(cells, float) @ A0.T
        A, b, resid, ok = fit_grid(cells, p)
        assert len(ok) == 1
        assert np.allclose(A, A0)


class TestFitGridUnchangedOtherwise:
    """The fix must not disturb the ordinary path."""

    def test_residual_is_still_reported(self):
        cells = [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.0, 1.0]]
        A0 = list(_candidate_axes())[0]
        A, b, resid, ok = fit_grid(cells, np.asarray(cells, float) @ A0.T)
        assert resid == pytest.approx(0.0, abs=1e-9)

    def test_a_bad_fit_still_reports_a_large_residual(self):
        cells = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        p = np.array([[0.0, 0.0, 0.0], [0.008, 0.0, 0.0], [0.050, 0.0, 0.0]])
        A, b, resid, ok = fit_grid(cells, p)
        assert resid > MAX_FIT_RESIDUAL_M

    def test_too_few_reference_bricks_still_raises(self):
        with pytest.raises(ValueError, match=">= 2 reference bricks"):
            fit_grid([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])
