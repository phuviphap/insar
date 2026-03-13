import numpy as np

class SLCAmplitudeCalibrator:
    def __init__(self, width, precision='f', byteswap=False, maskfile=None):
        """
        Parameters
        ----------
        width : int
            Width of SLC image (number of pixels per row).
        precision : str
            'f' = complex float32 (default), 's' = complex int16.
        byteswap : bool
            Whether to swap bytes for endian correction.
        maskfile : str or None
            Optional mask file path (binary). One byte per pixel per row.
        """
        self.width = width
        self.precision = precision
        self.byteswap = byteswap
        self.maskfile = maskfile

    def _read_mask_line(self, mask_fid):
        """Read one line of mask or return zeros if no maskfile."""
        if mask_fid is None:
            return np.zeros(self.width, dtype=np.uint8)
        maskline = np.frombuffer(mask_fid.read(self.width), dtype=np.uint8)
        if maskline.size < self.width:
            maskline = np.pad(maskline, (0, self.width - maskline.size))
        return maskline

    def compute(self, filename):
        """
        Compute mean amplitude, number of non-zero and zero pixels.
        Filters out NaN amplitudes automatically.
        """
        # dtype based on precision
        if self.precision == 's':
            dtype = np.dtype([('r', np.int16), ('i', np.int16)])
        else:
            dtype = np.dtype([('r', np.float32), ('i', np.float32)])

        if self.byteswap:
            dtype = dtype.newbyteorder('S')

        sumamp = 0.0
        nof_pixels = 0
        nof_zero_pixels = 0

        mask_fid = open(self.maskfile, 'rb') if self.maskfile else None

        with open(filename, 'rb') as f:
            while True:
                buf = f.read(dtype.itemsize * self.width)
                if not buf:
                    break
                line = np.frombuffer(buf, dtype=dtype)
                # convert structured dtype → complex
                camp = line['r'].astype(np.float32) + 1j * line['i'].astype(np.float32)
                amp = np.abs(camp)

                maskline = self._read_mask_line(mask_fid)

                # valid pixels: non-NaN, amplitude > threshold, not masked
                valid = (~np.isnan(amp)) & (amp > 0.001) & (maskline == 0)
                sumamp += amp[valid].sum()
                nof_pixels += np.count_nonzero(valid)
                nof_zero_pixels += np.count_nonzero(~valid)

        if mask_fid:
            mask_fid.close()

        calib_factor = sumamp / nof_pixels if nof_pixels > 0 else 0.0

        return {
            "filename": filename,
            "mean_amplitude": calib_factor,
            "non_zero_pixels": nof_pixels,
            "zero_pixels": nof_zero_pixels
        }