# ruff: noqa: E501  (BibTeX lines are kept whole)
"""What to cite: the package, and the methods behind each analysis.

The BibTeX here is the same as in the documentation's bibliography, so a paper
cites what the docs do.
"""

from __future__ import annotations

__all__ = ["PACKAGE_DOI", "REFERENCES", "references_for"]

#: Zenodo concept DOI: every release of the package.
PACKAGE_DOI = "10.5281/zenodo.22801019"

#: BibTeX for the method papers, by citation key.
REFERENCES = {
    "gunel1974": r"""@article{gunel1974,
  author  = {Gunel, Erdogan and Dickey, James},
  title   = {Bayes Factors for Independence in Contingency Tables},
  journal = {Biometrika},
  volume  = {61},
  number  = {3},
  pages   = {545--557},
  year    = {1974},
  doi     = {10.1093/biomet/61.3.545}
}""",
    "jamil2017": r"""@article{jamil2017,
  author  = {Jamil, Tahira and Ly, Alexander and Morey, Richard D. and
             Love, Jonathon and Marsman, Maarten and Wagenmakers, Eric-Jan},
  title   = {Default {``Gunel and Dickey''} {B}ayes Factors for Contingency
             Tables},
  journal = {Behavior Research Methods},
  volume  = {49},
  number  = {2},
  pages   = {638--652},
  year    = {2017},
  doi     = {10.3758/s13428-016-0739-8}
}""",
    "rouder2009": r"""@article{rouder2009,
  author  = {Rouder, Jeffrey N. and Speckman, Paul L. and Sun, Dongchu and
             Morey, Richard D. and Iverson, Geoffrey},
  title   = {Bayesian t Tests for Accepting and Rejecting the Null Hypothesis},
  journal = {Psychonomic Bulletin \& Review},
  volume  = {16},
  number  = {2},
  pages   = {225--237},
  year    = {2009},
  doi     = {10.3758/PBR.16.2.225}
}""",
    "rouder2012": r"""@article{rouder2012,
  author  = {Rouder, Jeffrey N. and Morey, Richard D.},
  title   = {Default {Bayes} Factors for Model Selection in Regression},
  journal = {Multivariate Behavioral Research},
  year    = {2012},
  volume  = {47},
  number  = {6},
  pages   = {877--903},
  doi     = {10.1080/00273171.2012.734737},
}""",
    "liang2008": r"""@article{liang2008,
  author  = {Liang, Feng and Paulo, Rui and Molina, German and Clyde, Merlise A. and Berger, Jim O.},
  title   = {Mixtures of $g$ Priors for {Bayesian} Variable Selection},
  journal = {Journal of the American Statistical Association},
  year    = {2008},
  volume  = {103},
  number  = {481},
  pages   = {410--423},
  doi     = {10.1198/016214507000001337},
}""",
    "ly2016": r"""@article{ly2016,
  author  = {Ly, Alexander and Verhagen, Josine and Wagenmakers, Eric-Jan},
  title   = {Harold {J}effreys's Default {B}ayes Factor Hypothesis Tests:
             Explanation, Extension, and Application in Psychology},
  journal = {Journal of Mathematical Psychology},
  volume  = {72},
  pages   = {19--32},
  year    = {2016},
  doi     = {10.1016/j.jmp.2015.06.004}
}""",
    "kass1992": r"""@article{kass1992,
  author  = {Kass, Robert E. and Vaidyanathan, Suresh K.},
  title   = {Approximate {Bayes} Factors and Orthogonal Parameters, with Application to Testing Equality of Two Binomial Proportions},
  journal = {Journal of the Royal Statistical Society: Series B (Methodological)},
  year    = {1992},
  volume  = {54},
  number  = {1},
  pages   = {129--144},
  doi     = {10.1111/j.2517-6161.1992.tb01868.x},
}""",
    "gronau2021": r"""@article{gronau2021,
  author  = {Gronau, Quentin F. and Raj K. N., Akash and Wagenmakers, Eric-Jan},
  title   = {Informed {Bayesian} Inference for the {A/B} Test},
  journal = {Journal of Statistical Software},
  year    = {2021},
  volume  = {100},
  number  = {17},
  pages   = {1--39},
  doi     = {10.18637/jss.v100.i17},
}""",
    "kish1965": r"""@book{kish1965,
  author    = {Kish, Leslie},
  title     = {Survey Sampling},
  publisher = {Wiley},
  address   = {New York},
  year      = {1965},
}""",
    "savitsky2016": r"""@article{savitsky2016,
  author  = {Savitsky, Terrance D. and Toth, Daniell},
  title   = {{Bayesian} Estimation Under Informative Sampling},
  journal = {Electronic Journal of Statistics},
  year    = {2016},
  volume  = {10},
  number  = {1},
  pages   = {1677--1708},
  doi     = {10.1214/16-EJS1153},
}""",
}

#: The method papers behind each analysis's Bayes factor.
_BY_ANALYSIS = {
    "compare_proportions": ("kass1992", "gronau2021"),
    "estimate_mean": ("rouder2009",),
    "compare_means": ("rouder2009",),
    "compare_groups": ("rouder2009",),
    "estimate_regression": ("liang2008", "rouder2012"),
    "estimate_correlation": ("ly2016",),
    "compare_shares": ("gunel1974", "jamil2017"),
}


def references_for(analysis: str, weighted: bool = False) -> list[str]:
    """Citation keys for an analysis's methods.

    Parameters
    ----------
    analysis : str
        The analysis's name, as on a result.
    weighted : bool, default False
        Whether survey weights entered, which adds Kish's effective sample
        size and the pseudo-posterior it scales.

    Returns
    -------
    list of str
        Keys into :data:`REFERENCES`, possibly empty.
    """
    keys = list(_BY_ANALYSIS.get(analysis, ()))
    if weighted:
        keys += ["kish1965", "savitsky2016"]
    return keys
