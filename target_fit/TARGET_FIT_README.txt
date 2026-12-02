Target-core training recipe: Bentheimer or WF1, separately
==========================================================
Unzip this small local pack and Pak_fixedY_inference_local.zip into the same
directory. Use Python with NumPy, SciPy, Pillow, psutil and PyTorch. The training
mode needs deterministic BF16 CUDA. No CT pixels, labels, weights or test paths
are included. Supply the exact, lawfully available CT and custom Y8 files named
in the two TRAIN104 lists (not the public four-phase masks).

  python -I -B fit_external.py self-test
  python -I -B fit_external.py verify-inputs --core Bentheimer --group bentheimer_core1 CT_FOLDER Y8_FOLDER
  python -I -B fit_external.py verify-inputs --core WF1 --group wf1_base BASE_CT BASE_Y8 --group wf1_middle MIDDLE_CT MIDDLE_Y8

The input command checks the full file hashes, then recomputes material counts,
gray levels, and native-band scales. Source section IDs and ending hashes are
recorded in target_fit_recipe.json. No segmentation or validation data are used.

Optional explicit replay (not needed to verify the paper's existing scores):

  python -I -B fit_external.py train --core Bentheimer --group bentheimer_core1 CT_FOLDER Y8_FOLDER --arm V588 --initial Pak --source-weights PAK_V588_FILE --output new_fit_directory

Use Gaussian_v and its matching Pak checkpoint to run the Gaussian control;
use --initial scratch without --source-weights to use the original random
initialization. For WF1 provide both groups as above. The 832-event training
loop is extracted from the archived implementation, not a replacement model.
Two updates are part of 832 and their exact inputs are checked before continuing.
The final comparison is a tensor digest, not an assertion that all CUDA builds
produce identical results. The existing inference pack verifies the archived
checkpoint files, not the serialization of a new run. One worker per output
tree; no background jobs, downloads, or reuse of another core's pixel scale.

This is a local reproduction aid; it does not authorize disclosure. No actual
external research fit was rerun to prepare this package. See the local receipt
for the input and synthetic CPU checks that were performed.
