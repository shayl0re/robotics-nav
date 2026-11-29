# Epipolar Geometry: Disparity-Depth Relation

## 1. Setup
Two cameras with identical intrinsics (focal length *f* in pixels, principal point *(c_x, c_y)*) are
separated by a baseline *B* along the x-axis, with parallel optical axes (a **rectified** pair).
A 3-D point *P = (X, Y, Z)* is expressed in the **left** camera frame; the right camera is at *(B, 0, 0)*.

## 2. Projection into each image
Pinhole model, `x = f * X / Z + c_x`, `y = f * Y / Z + c_y`:

- Left:  `x_L = f * X / Z + c_x`,  `y_L = f * Y / Z + c_y`
- Right: `x_R = f * (X - B) / Z + c_x`,  `y_R = f * Y / Z + c_y`

## 3. Disparity
Because both cameras share the same Y and Z, `y_L = y_R`, so the match lies on the **same row**.
Subtracting the x-coordinates gives the disparity:

```
d = x_L - x_R = f * X / Z - f * (X - B) / Z = f * B / Z
```

Solving for depth:

```
Z = f * B / d
```

Depth is inversely proportional to disparity: near objects shift a lot between the two views,
far objects barely move. (Similar triangles: the triangle P-C_L-C_R with base B and height Z is
similar to the image-plane triangle with base d and height f.)

## 4. Why the search is 1-D (epipolar constraint)
For general cameras with relative pose *(R, t)*, a point *x_L* in the left image must lie on the
line `l_R = F x_L` in the right image, i.e. `x_R^T F x_L = 0` with `F = K^-T E K^-1` and
`E = [t]_x R`.

For the rectified pair `R = I`, `t = (-B, 0, 0)`:

```
E = [t]_x = | 0  0  0 |
            | 0  0  B |      ->   x_R^T E x_L = B * (y_L - y_R) = 0   =>   y_L = y_R
            | 0 -B  0 |
```

(up to sign convention). The epipolar lines are therefore the image rows, and stereo matching
(`cv2.StereoSGBM`) only searches along x.

## 5. Depth error
Differentiating `Z = f B / d`:

```
dZ = -(f B / d^2) dd = -(Z^2 / (f B)) dd
```

A fixed disparity error *dd* (about 1 px) gives a depth error that grows with **Z squared**. Example:
f = 700 px, B = 0.12 m, dd = 1 px gives dZ = 0.4 m at Z = 5 m but about 6.5 m at Z = 20 m.
Larger baseline or longer focal length means better far-range accuracy.

## 6. Link to the monocular estimate
`distance.py` uses one camera and a known object height *H*: `Z = f * H / h`.
Stereo needs no size assumption but needs two calibrated, rectified views. `stereo_depth.py`
computes `Z = f B / d` per pixel and reports the median over each detected box, so the two
estimates can be compared.
