"""
This module requires extra installs: ``pip install 'opendp[scikit-learn]'``

TV-aware privacy accounting (Ghazi & Issa, *Total Variation Meets Differential Privacy*).
The extra provides numpy and scipy, which the accountant and calculators use.

For convenience, all the members of this module are also available from :py:mod:`opendp.prelude`.
We suggest importing under the conventional name ``dp``:

.. code:: pycon

    >>> import opendp.prelude as dp

The members of this module will then be accessible at ``dp.tv``.

Every mechanism carries (epsilon, delta, eta): (epsilon, delta)-DP plus eta,
the largest total variation between its output distributions on neighboring
inputs. Tracking eta gives tighter composition, closure under subsampling, an
explicit membership-inference bound (attacker advantage <= eta), and sharper
local-DP utility bounds.

This is the pure-Python prototype. The accountant, calculators and bounds
need only numpy and scipy, not the compiled library. The functions in the "OpenDP integration" group
build OpenDP measurements and need the compiled library.

.. code:: pycon

    >>> from opendp.extras.tv import TVAccountant, laplace_tv
    >>> eta = laplace_tv(scale=1.0)            # Laplace with epsilon = 1
    >>> tv_aware = TVAccountant().add(1.0, 0.0, eta, count=10)
    >>> dp_only = TVAccountant().add(1.0, 0.0, None, count=10)
    >>> tv_aware.delta(2.0) < dp_only.delta(2.0)
    True
"""

from opendp.extras.tv._numerics import TVParameterError
from opendp.extras.tv._region import (
    TVParams,
    alpha,
    check_params,
    dominating_mechanism,
    dominating_probs,
    max_tv,
    region_delta,
    region_delta_from_vertices,
    region_tradeoff,
    region_vertices,
)
from opendp.extras.tv._calculators import (
    discrete_gaussian_tv,
    discrete_laplace_tv,
    gaussian_tv,
    gdp_tv,
    laplace_tv,
    randomized_response_bool_tv,
    randomized_response_tv,
    sample_staircase,
    staircase_a,
    staircase_abs_cdf,
    staircase_gamma,
    staircase_tv,
    staircase_tv_paper,
)
from opendp.extras.tv._accountant import TVAccountant, compose_tv, kairouz_delta
from opendp.extras.tv._subsample import amplify_eta, amplify_tv, sampling_rate
from opendp.extras.tv._local import (
    binary_erasure_mechanism,
    channel_ldp_epsilon,
    channel_tv,
    erase_params,
    erasure_channel,
    ldp_chi2_bound,
    ldp_kl_contraction,
    ldp_max_f_divergence,
    rr_erasure_channel,
    rr_erasure_probs,
    sample_rr_erasure,
)
from opendp.extras.tv._dpsgd import DPSGDProfile, OpacusTVAccountant, dpsgd_tv_profile, gdp_delta
from opendp.extras.tv._opendp import (
    amplify_without_replacement_tv,
    group_privacy_tv,
    inner_measure,
    make_drop_tv,
    make_erasure,
    make_gaussian_tv,
    make_laplace_tv,
    make_randomized_response_bool_tv,
    make_randomized_response_erasure,
    make_randomized_response_tv,
    make_staircase,
    make_tv_composition,
    make_tv_to_profile,
    make_with_tv,
    with_tv,
)

__all__ = [
    "TVParameterError",
    "TVParams",
    # region
    "alpha",
    "check_params",
    "dominating_mechanism",
    "dominating_probs",
    "max_tv",
    "region_delta",
    "region_delta_from_vertices",
    "region_tradeoff",
    "region_vertices",
    # calculators
    "discrete_gaussian_tv",
    "discrete_laplace_tv",
    "gaussian_tv",
    "gdp_tv",
    "laplace_tv",
    "randomized_response_bool_tv",
    "randomized_response_tv",
    "sample_staircase",
    "staircase_a",
    "staircase_abs_cdf",
    "staircase_gamma",
    "staircase_tv",
    "staircase_tv_paper",
    # accountant
    "TVAccountant",
    "compose_tv",
    "kairouz_delta",
    # subsampling
    "amplify_eta",
    "amplify_tv",
    "sampling_rate",
    # local DP
    "binary_erasure_mechanism",
    "channel_ldp_epsilon",
    "channel_tv",
    "erase_params",
    "erasure_channel",
    "ldp_chi2_bound",
    "ldp_kl_contraction",
    "ldp_max_f_divergence",
    "rr_erasure_channel",
    "rr_erasure_probs",
    "sample_rr_erasure",
    # DP-SGD
    "DPSGDProfile",
    "OpacusTVAccountant",
    "dpsgd_tv_profile",
    "gdp_delta",
    # OpenDP integration (needs the compiled library)
    "amplify_without_replacement_tv",
    "group_privacy_tv",
    "inner_measure",
    "make_drop_tv",
    "make_erasure",
    "make_gaussian_tv",
    "make_laplace_tv",
    "make_randomized_response_bool_tv",
    "make_randomized_response_erasure",
    "make_randomized_response_tv",
    "make_staircase",
    "make_tv_composition",
    "make_tv_to_profile",
    "make_with_tv",
    "with_tv",
]
