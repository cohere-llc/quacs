# Copyright (C) 2026 University of Arizona and University Corporation for Atmospheric Research
# SPDX-License-Identifier: Apache-2.0
"""A QUACS configuration that fails, to check that the error is reported with its location."""


def broken() -> None:
    raise ValueError("This configuration fails on purpose.")


broken()
