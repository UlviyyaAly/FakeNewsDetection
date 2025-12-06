# test.py  — GPU yoxlama skripti
# DirectML (Windows) və CUDA (WSL/Linux) hər ikisini yoxlayır.
import sys
import platform
import tensorflow as tf
try:
    import numpy as np
except Exception:
    np = None

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("TensorFlow:", tf.__version__)
print("Built with CUDA?:", tf.test.is_built_with_cuda())

# Windows-native GPU (DirectML)
dml = tf.config.list_physical_devices("DML")
print("DML devices:", dml)

# CUDA GPU (WSL/Linux və ya native CUDA)
gpus = tf.config.list_physical_devices("GPU")
print("CUDA GPUs:", gpus)

# Kiçik bir test: 512x512 matmul (GPU varsa orada icra olunacaq)
x = tf.random.uniform((512, 512))
y = tf.random.uniform((512, 512))
z = tf.matmul(x, y)
print("Matmul ok. z shape:", z.shape)

# Kritik versiyalar (uyğunluq üçün)
if np is not None:
    print("NumPy:", np.__version__)
else:
    print("NumPy: not installed")
