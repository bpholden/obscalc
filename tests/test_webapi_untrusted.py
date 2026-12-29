"""Malformed and hostile web requests.

``calculate`` is handed request parameters straight from the network, so bad
input has to come back as a message: never an exception, a file read from outside
the data directories, or a number JSON cannot carry.
"""

import json

import pytest

from obscalc import config, photometry, webapi
from obscalc.webapi import (
    MAX_BINNING,
    NO_OVERLAP_MESSAGE,
    NOT_FINITE_MESSAGE,
    calculate,
)

COMMON = {
    "mag": "15.0",
    "mtype": "2",
    "seeing": "1.0",
    "airmass": "1.1",
    "exptime": "900",
    "binning": "1x1",
    "redshift": "0.0",
    "template": "G5V_pickles_27.fits",
    "ffilter": "Buser_V.dat",
}
SLITS = {"apf": "W", "hires": "C5", "kast": "1.0", "lris": "1.0", "deimos": "1.0"}


def request(inst="apf", **override):
    return {**COMMON, "inst": inst, "slitwidth": SLITS[inst], **override}


def assert_refused(payload, label):
    assert label in payload["msg"]
    assert payload["wave"] == []


# --- file names -----------------------------------------------------------


@pytest.mark.parametrize(
    "key,label", [("template", "Template"), ("ffilter", "Filter")]
)
@pytest.mark.parametrize(
    "name",
    [
        "/etc/passwd",
        "/proc/self/environ",
        "/dev/zero",
        "/no/such/file",
        "../filters/Buser_V.dat",
        "~/x",
        ".",
        "/",
        "\0",
        "nope",
    ],
)
def test_only_listed_data_files_are_accepted(key, label, name, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("tried to open a file")

    monkeypatch.setattr(photometry, "read_filter", fail)
    monkeypatch.setattr(photometry, "read_template", fail)
    payload = calculate(request(**{key: name}))
    assert_refused(payload, label)
    # Whether the file exists must not show, nor the name be sent back.
    assert payload["msg"] == f"Inappropriate value for the input parameter {label}"


def test_a_full_path_to_a_real_data_file_is_still_refused():
    path = config.filter_dir() / "Buser_V.dat"
    assert path.exists()
    assert_refused(calculate(request(ffilter=str(path))), "Filter")


def test_gz_suffix_stays_optional(tmp_path, monkeypatch):
    # config.resolve finds x.fits.gz when asked for x.fits, so this must too.
    monkeypatch.setattr(
        config, "available_templates", lambda: ["G5V_pickles_27.fits.gz"]
    )
    assert calculate(request())["msg"] == ""


def test_the_python_api_still_accepts_paths():
    wave, _ = photometry.read_filter(str(config.filter_dir() / "Buser_V.dat"))
    assert wave.size > 0


# --- numbers --------------------------------------------------------------


@pytest.mark.parametrize("key", list(webapi._NUMERIC_LABELS))
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e308", "-1e308"])
def test_non_finite_and_huge_numbers_are_refused(key, value):
    assert_refused(calculate(request(**{key: value})), webapi._NUMERIC_LABELS[key])


@pytest.mark.parametrize(
    "key,value,label",
    [
        ("seeing", "1e-300", "Seeing"),
        ("seeing", "0", "Seeing"),
        ("airmass", "-5", "Airmass"),
        ("airmass", "0.5", "Airmass"),
        ("redshift", "-1", "Redshift"),
        ("exptime", "0", "Exp. time"),
        ("binning", "0x0", "CCD Binning"),
        ("binning", "-1x1", "CCD Binning"),
        ("binning", f"{MAX_BINNING + 1}x1", "CCD Binning"),
        ("binning", f"1x{MAX_BINNING + 1}", "CCD Binning"),
        ("binning", "9" * 5000 + "x1", "CCD Binning"),
    ],
)
def test_unphysical_values_are_refused(key, value, label):
    assert_refused(calculate(request(**{key: value})), label)


@pytest.mark.parametrize("inst", ["kast", "lris", "deimos"])
@pytest.mark.parametrize("slit", ["nan", "inf", "-inf", "0", "-1", "1e300", "wide"])
def test_slit_widths_must_be_sensible(inst, slit):
    assert_refused(calculate(request(inst, slitwidth=slit)), "Slitwidth")


@pytest.mark.parametrize("cwave", ["nan", "inf", "-inf", "1e400", "red"])
def test_deimos_central_wavelength_must_be_a_real_number(cwave):
    payload = calculate(request("deimos", cwave=cwave))
    assert_refused(payload, "Central Wavelength")


# --- results --------------------------------------------------------------


@pytest.mark.parametrize("inst", list(SLITS))
@pytest.mark.parametrize("templated", [True, False])
def test_every_accepted_limit_gives_valid_json(inst, templated):
    """The limits are only useful if everything inside them is safe."""
    extra = {} if templated else {"template": "", "ffilter": ""}
    cases = [{}, {"binning": f"{MAX_BINNING}x{MAX_BINNING}"}]
    cases += [
        {key: str(limit)} for key, limits in webapi._LIMITS.items() for limit in limits
    ]
    for case in cases:
        payload = calculate(request(inst, **extra, **case))
        assert payload["msg"] == "", case
        assert payload["errormsg"] != NOT_FINITE_MESSAGE, case
        json.dumps(payload, allow_nan=False)


def test_a_non_finite_result_is_reported_not_returned(monkeypatch):
    real = webapi.run_sides

    def broken(*args):
        result = real(*args)
        result.sn[3] = float("nan")
        return result

    monkeypatch.setattr(webapi, "run_sides", broken)
    payload = calculate(request())
    assert payload["errormsg"] == NOT_FINITE_MESSAGE
    assert payload["wave"] == []
    json.dumps(payload, allow_nan=False)


@pytest.mark.parametrize("mtype", ["1", "2"])
def test_a_template_with_no_flux_in_the_filter_is_a_mismatch(mtype):
    # The template spans the filter, but is zero there once redshifted.
    payload = calculate(
        request(
            template="M5V_pickles_44.fits",
            ffilter="sdss_g.dat",
            redshift="1.9094315512",
            mtype=mtype,
        )
    )
    assert payload["errormsg"] == NO_OVERLAP_MESSAGE
    assert payload["wave"] == []
