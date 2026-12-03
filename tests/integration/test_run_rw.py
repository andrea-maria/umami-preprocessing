from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
from ftag.mock import JET_VARS, get_mock_file

from upp.main import main
from upp.utils.plot_reweighting import main as plot_reweighting

JET_VARS += [("eventNumber", "i4")]

this_dir = Path(__file__).parent


class TestRunRW:
    def generate_mock(self, out_file, N=1_000):
        _, f = get_mock_file(num_jets=N, fname=out_file)
        f["jets"]["eventNumber"] = np.arange(N, dtype="i4")
        f.close()

    def setup_method(self, method):
        os.makedirs("tmp/upp-tests/integration/temp_workspace/ntuples", exist_ok=True)
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data1.h5")
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data2.h5")
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data3.h5")
        print(f"setup_method method: {method.__name__}")

    def teardown_method(self, method):
        subprocess.run(["rm", "-r", "tmp"], check=True)
        print(f"teardown_method method: {method.__name__}")

    @property
    def no(self):
        return [
            "--no-resample",
            "--no-merge",
            "--no-norm",
            "--no-plot",
            "--no-prep",
        ]

    def _run_split(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_rw.yaml")),
            "--split",
            "train",
            "--split-components",
            *self.no,
        ]
        main(args)
        outpath = Path("tmp/upp-tests/integration/temp_workspace/split-components")

        assert (outpath / "organised-components.yaml").exists(), (
            "Organised components file not found"
        )

        for container in ["data1.h5", "data2.h5", "data3.h5"]:
            assert (outpath / container).exists()
            component = "highpt_zprime" if container == "data3.h5" else "lowpt_ttbar"
            # We expect S * F number of output files, where S is the number of
            # splits and F is the number of flavours
            exp_files = [
                f"output_{split}_{component}_{flavour}.h5"
                for split in ["train", "val", "test"]
                for flavour in ["bjets", "cjets", "ujets", "taujets"]
            ]
            for exp_file in exp_files:
                assert (outpath / container / exp_file).exists(), (
                    f"Expected file {exp_file} not found in {outpath} : "
                    f"Contains {os.listdir(outpath / container)}"
                )

    def _calculate_weights(self):
        args = [
            "--config",
            str(Path(this_dir / "fixtures/test_config_rw.yaml")),
            "--rw",
            *self.no,
        ]
        main(args)
        outpath = Path("tmp/upp-tests/integration/temp_workspace/test_out")
        hist_file = outpath / "histograms.h5"
        assert hist_file, "Histograms file not found"
        with h5py.File(hist_file, "r") as f:
            print("the stuf?", f.keys())
            assert f.keys() == {
                "jets",
                "tracks",
            }, f"Expected 'jets' key in histograms file only found {f.keys()}"
            jets = f["jets"]
            for dist_target in ["mean", "min", "max", "uniform"]:
                rw_str = f"weight_jets_pt_eta_target_{dist_target}_class_label"
                assert rw_str in jets, f"{rw_str}' in jets group"
                w = jets[rw_str]
                assert w.keys() == {"bins", "class_var", "rw_vars", "weights"}

    def _rw_merge(self):
        for split in ["train", "val", "test"]:
            args = [
                "--config",
                str(Path(this_dir / "fixtures/test_config_rw.yaml")),
                "--rwm",
                "--split",
                split,
                *self.no,
            ]
            main(args)
            outpath = Path("tmp/upp-tests/integration/temp_workspace/test_out")
            assert (outpath / split).exists(), f"Output directory for split {split} not found"
            outfile = outpath / f"pp_output_{split}_vds.h5"
            assert outfile.exists()
            with h5py.File(outfile, "r") as f:
                assert "jets" in f, "Expected 'jets' group in output file"
                print("LOL", f.attrs, f["jets"].attrs, f["jets"].attrs.keys())

                assert "class_label" in f["jets"].attrs, (
                    "Expected 'class_label' attribute in 'jets' group of output file"
                )
                assert "class_label" in f["jets"].dtype.names

    def test_rw(self):
        self._run_split()
        self._calculate_weights()
        self._rw_merge()
        self._plot_reweighting()

    def _plot_reweighting(self):
        out_dir = Path("tmp/upp-tests/integration/temp_workspace/test_out/reweight_plots")
        plot_reweighting(
            ["--config", str(Path(this_dir / "fixtures/test_config_rw.yaml")), "--split", "val"]
        )
        expected = [
            f"weight_jets_pt_eta_target_{target}_class_label__{var}_{kind}.png"
            for target in ["mean", "min", "max", "uniform", "0"]
            for var in ["pt", "eta"]
            for kind in ["unweighted", "weighted"]
        ]
        expected += [
            f"weight_tracks_deta_target_mean_leptonID__deta_{kind}.png"
            for kind in ["unweighted", "weighted"]
        ]
        for name in expected:
            assert (out_dir / name).exists(), f"{name} not in {sorted(os.listdir(out_dir))}"

    @pytest.mark.parametrize(
        ("fp_vars", "dphi_dtype"), [("[eta, deta]", np.float16), ("all", np.float32)]
    )
    def test_split_components_full_precision_vars(self, fp_vars, dphi_dtype):
        """Variables in split_components_full_precision_vars keep their input dtype.

        Other floats are stored as float16 in the component files, except those whose
        name contains pt, energy or mass; "all" keeps every input dtype.
        """
        workspace = Path("tmp/upp-tests/integration/temp_workspace")
        text = (this_dir / "fixtures/test_config_rw.yaml").read_text()
        assert text.count("\nglobal:\n") == 1
        text = text.replace(
            "\nglobal:\n", f"\nglobal:\n  split_components_full_precision_vars: {fp_vars}\n"
        )
        config = workspace / "test_config_rw_fp_vars.yaml"
        config.write_text(text)

        main(["--config", str(config), "--split", "train", "--split-components", *self.no])

        outfile = workspace / "split-components" / "data1.h5" / "output_train_lowpt_ttbar_bjets.h5"
        with h5py.File(outfile, "r") as f:
            jets = f["jets"].dtype
            tracks = f["tracks"].dtype
        assert jets["eta"] == np.float32
        assert jets["pt"] == np.float32
        assert tracks["deta"] == np.float32
        assert tracks["dphi"] == dphi_dtype

    def _rename_mock_group(self, fname, old="jets", new="objects"):
        """Rename the main object group in a mock file (jets -> objects)."""
        with h5py.File(fname, "a") as f:
            f.move(old, new)

    def test_rw_custom_object_name(self):
        """End-to-end reweighting with a non-"jets" object group name.

        Guards against hardcoded "jets" references: the input group is renamed
        to "objects" and the config sets global_name: objects. Every stage must
        honour the configured name rather than assuming "jets".
        """
        for container in ["data1.h5", "data2.h5", "data3.h5"]:
            self._rename_mock_group(f"tmp/upp-tests/integration/temp_workspace/ntuples/{container}")

        config = str(Path(this_dir / "fixtures/test_config_rw_custom_name.yaml"))

        # Split
        main(["--config", config, "--split", "train", "--split-components", *self.no])

        # Calculate weights
        main(["--config", config, "--rw", *self.no])
        hist_file = Path("tmp/upp-tests/integration/temp_workspace/test_out/histograms.h5")
        with h5py.File(hist_file, "r") as f:
            assert f.keys() == {"objects", "tracks"}, (
                f"Expected 'objects'/'tracks' groups, found {f.keys()}"
            )

        # Merge with weights
        for split in ["train", "val", "test"]:
            main(["--config", config, "--rwm", "--split", split, *self.no])
            outfile = Path(
                f"tmp/upp-tests/integration/temp_workspace/test_out/pp_output_{split}_vds.h5"
            )
            assert outfile.exists()
            with h5py.File(outfile, "r") as f:
                assert "objects" in f, "Expected 'objects' group in output file"
                assert "jets" not in f, "Output must not contain a hardcoded 'jets' group"
                assert "class_label" in f["objects"].attrs
                assert "class_label" in f["objects"].dtype.names

    def test_rw_custom_flavours(self):
        """End-to-end reweighting with a user-supplied custom class_config.

        The mock "jets" group is renamed to "objects" and the config points
        class_config at a custom classes yaml (given as a path relative to
        base_dir) defining non-standard classes (heavy/light). Proves custom
        classes work end-to-end for a non-jet object and that a relative
        class_config path resolves against base_dir.
        """
        for container in ["data1.h5", "data2.h5", "data3.h5"]:
            self._rename_mock_group(f"tmp/upp-tests/integration/temp_workspace/ntuples/{container}")

        # Copy the custom classes file into base_dir so the relative
        # class_config path in the config resolves against base_dir.
        base_dir = Path("tmp/upp-tests/integration/temp_workspace")
        shutil.copy(this_dir / "fixtures/custom_flavours.yaml", base_dir / "custom_flavours.yaml")

        config = str(Path(this_dir / "fixtures/test_config_rw_custom_flavours.yaml"))

        main(["--config", config, "--split", "train", "--split-components", *self.no])
        main(["--config", config, "--rw", *self.no])

        for split in ["train", "val", "test"]:
            main(["--config", config, "--rwm", "--split", split, *self.no])
            outfile = Path(
                f"tmp/upp-tests/integration/temp_workspace/test_out/pp_output_{split}_vds.h5"
            )
            assert outfile.exists()
            with h5py.File(outfile, "r") as f:
                assert "objects" in f, "Expected 'objects' group in output file"
                assert "jets" not in f, "Output must not contain a hardcoded 'jets' group"
                assert "class_label" in f["objects"].dtype.names
                labels = [
                    x.decode() if isinstance(x, bytes) else str(x)
                    for x in f["objects"].attrs["class_label"]
                ]
                assert labels == ["heavy", "light"], f"Expected custom flavours, found {labels}"

    def test_rw_unequal_objects(self):
        """Test reweighting when a file has fewer objects than num_global_objects_estimate.

        Previously this would crash with an assertion error. After the fix,
        get_input_readers() caps per-reader object counts at available objects and
        the batch loop handles StopIteration from shorter readers.
        """
        # Overwrite data1.h5 with a smaller mock — after per-flavour splitting
        # some flavour files will have fewer objects than num_global_objects_estimate
        self.generate_mock("tmp/upp-tests/integration/temp_workspace/ntuples/data1.h5", N=500)
        self._run_split()
        self._calculate_weights()
        self._rw_merge()
