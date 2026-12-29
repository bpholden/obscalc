"""What a web-facing instrument backend has to provide.

:mod:`obscalc.webapi` handles everything common to all spectrographs -- the
magnitude, exposure time, seeing, airmass, template and binning -- and delegates
the rest here.  A backend owns the parameters only its own instrument
understands: how ``slitwidth`` is spelled, whether there is a dichroic, a
grating, a grism or a central wavelength, and which throughput curve applies.

A backend describes its detectors rather than assuming there is one.  Kast
splits the beam with a dichroic and gives the two sides different resolutions,
read noise and throughput, so :meth:`Backend.sides` returns one
:class:`~obscalc.s2n.Side` per detector and the engine runs once for each.
"""

import abc
import math

#: Widest slit a web request may ask for, in arcsec.
MAX_SLIT_WIDTH = 60.0


class ParameterError(ValueError):
    """A request parameter this instrument cannot accept.

    The message is shown to the user through the web layer's ``msg`` field, so
    it should name the parameter the way the form labels it.
    """


def slit_width(values, default):
    """The ``slitwidth`` parameter of a request as a width in arcsec.

    For the instruments whose slit is a width rather than a decker letter.
    NaN fails the comparison, so it is rejected along with infinities.
    """
    try:
        slit = float(values.get("slitwidth", default))
    except (TypeError, ValueError):
        slit = math.nan
    if not 0 < slit <= MAX_SLIT_WIDTH:
        raise ParameterError(
            "Inappropriate value for the input parameter Slitwidth: "
            f"expected a width in arcsec, more than 0 and at most {MAX_SLIT_WIDTH:g}"
        )
    return slit


class Backend(abc.ABC):
    """Adapter between a web request and one instrument."""

    #: Name the web forms post as ``inst``.
    name = ""

    #: Default wavelength grid limits in Angstroms, used when the caller does
    #: not give any.  A class attribute because the grid has to exist before
    #: :meth:`sides` can be called.  Subclasses must set it.
    default_range = None

    @abc.abstractmethod
    def sides(self, wave, values):
        """Return ``(telescope, [Side, ...])`` for the request.

        ``values`` holds the parameters after the generic coercion in
        :mod:`obscalc.webapi`, including ``bins`` and ``bind`` already split out
        of the ``binning`` string.  Each :class:`~obscalc.s2n.Side` carries the
        instrument for one detector, the indices into ``wave`` it records, and
        its throughput there.  Raise :class:`ParameterError` for anything this
        instrument rejects.
        """

    def extras(self, result, obs):
        """Instrument-specific derived quantities, or None.

        ``result`` is the :class:`~obscalc.s2n.StackedResult`.  Returns a mapping
        merged into the response; only APF has any -- the iodine counts,
        exposure meter reading and RV precision.
        """
        return None
