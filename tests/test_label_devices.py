"""Characterization tests for label_devices.derive_label."""

from graphbench import label_devices


def test_derive_label_pocl_cpu():
    name = "Intel(R) Core(TM) i5-8259U CPU @ 2.30GHz"
    assert label_devices.derive_label(name, "pocl-cpu") == "PoCL CPU"


def test_derive_label_host_cpu():
    assert label_devices.derive_label("Host CPU (native)", "host-cpu") == "Host CPU"


def test_derive_label_strips_trademark_markers():
    assert (
        label_devices.derive_label("Intel(R) Iris(R) Xe Graphics", "irisxe")
        == "Intel Iris Xe Graphics"
    )
    assert (
        label_devices.derive_label("AMD Radeon(TM) RX 6750 XT", "rx6750xt")
        == "AMD Radeon RX 6750 XT"
    )
