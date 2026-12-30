"""Use the production solver for COBRA models and optimise lightweight fixtures directly."""

import cobra
import pytest


@pytest.fixture(autouse=True)
def _fake_models_use_optimize(monkeypatch):
    import dpfa.utils.turnover as turnover

    real = turnover.solve_fluxes

    def dispatch(model, method=turnover.FLUX_METHOD_DEFAULT):
        if isinstance(model, cobra.Model):
            return real(model, method)
        return model.optimize().fluxes

    monkeypatch.setattr(turnover, "solve_fluxes", dispatch)
