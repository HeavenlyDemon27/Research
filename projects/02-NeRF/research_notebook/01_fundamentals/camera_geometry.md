
# Camera Geometry

## 1. World Coordinate System

A world coordinate system is a fixed 3D reference
frame used to describe the positions of objects
within an environment.

It uses three axes (X, Y, Z), with a common
origin (0, 0, 0).

All objects in the scene can be represented
relative to this reference frame.

## 2. Camera Coordinate System

A camera coordinate system is a 3D reference
frame associated with a camera.

Its origin is generally located at the camera's
optical center.

Its axes describe directions relative to the
camera's orientation.

Unlike the world coordinate system, it moves
and rotates with the camera.

## 3. Why Both Coordinate Systems Are Required

The world coordinate system provides a common
reference for the entire 3D scene.

The camera coordinate system describes the
position of objects relative to an individual
camera.

When multiple photographs are captured from
different viewpoints, camera coordinate systems
allow us to describe each camera's observation
of the same world.

Coordinate transformations connect the two.

## 4. Relevance to NeRF

NeRF uses multiple images captured from different
camera positions and orientations.

Camera information helps generate rays
corresponding to image pixels.

These rays are used to sample 3D positions
within the scene, which the NeRF network
uses to predict density and color.

## 5. Concepts to Study Next

- Camera pose
- Rotation and translation
- Coordinate transformations
- Camera intrinsics
- Camera extrinsics
- Camera ray generation

## 6. References

- Nerfstudio: Camera Models
  https://docs.nerf.studio/nerfology/model_components/visualize_cameras.html


## 7. Camera Geometry Learning Checklist

- [x] World coordinate system
- [x] Camera coordinate system
- [ ] Camera pose
- [ ] Rotation and translation
- [ ] Coordinate transformations
- [ ] Camera intrinsics
- [ ] Camera extrinsics
- [ ] Camera ray generation


## 8. Camera Pose

Camera pose describes the position and orientation
of a camera in a 3D environment.

Camera Pose = Position + Orientation

## 9. Translation

Translation describes the camera's position
in world coordinates.

It is represented by a 3D vector:

C = [Cx, Cy, Cz]^T

## 10. Rotation

Rotation describes the camera's orientation.

It is represented mathematically using
rotation matrices.

A rotation matrix changes the direction of
a vector while preserving its length.

## 11. Coordinate Transformations

Coordinate transformations convert a point
between different reference frames.

World-to-camera transformation:

Pc = Rcw(Pw - C)

Where:
- Pw = Point in world coordinates
- Pc = Point in camera coordinates
- C = Camera position in world coordinates
- Rcw = World-to-camera rotation matrix

## 12. Camera-to-World and World-to-Camera

Camera-to-world:

Pw = Rwc Pc + C

World-to-camera:

Pc = Rcw Pw + t

Where:

Rcw = Rwc^T

t = -Rcw C

Note: The extrinsic translation vector t is
not generally the same as the physical camera
position C.

## 13. Relevance to NeRF

Camera poses provide the information required
to relate multiple images to a common 3D scene.

NeRF uses camera information to generate
rays corresponding to image pixels.

These rays are subsequently used for
volumetric rendering and scene reconstruction.


## 14. Camera Intrinsics

Camera intrinsics describe the internal projection
properties of a camera.

Parameters:
- fx: Horizontal focal length in pixels
- fy: Vertical focal length in pixels
- cx: Horizontal principal point
- cy: Vertical principal point

Intrinsic matrix:

K = [[fx, 0, cx],
     [0, fy, cy],
     [0,  0,  1]]

## 15. Camera Extrinsics

Camera extrinsics describe the camera's position
and orientation relative to the world.

They consist of:
- R: Rotation matrix
- t: Translation vector

World-to-camera transformation:

Pc = R Pw + t

Camera position C and extrinsic translation t
are related by:

t = -RC

## 16. 3D-to-2D Projection

A 3D point in camera coordinates:

Pc = (X, Y, Z)

Normalized image coordinates:

x = X/Z
y = Y/Z

Pixel coordinates:

u = fx(X/Z) + cx
v = fy(Y/Z) + cy

Complete projection:

lambda p = K[R | t] Pw_h

Where Pw_h is the homogeneous world-coordinate
point and p = (u, v, 1).

## 17. Camera Ray Generation

Every image pixel corresponds to a ray
originating from the camera.

Pixel coordinates:

p = (u, v, 1)

Camera-space ray direction:

dc = K^-1 p

World-space ray direction:

dw = Rwc dc

Ray origin:

ow = C

Ray equation:

r(t) = ow + t dw

## 18. Relevance to NeRF

Camera ray generation converts image pixels
into 3D rays.

NeRF samples points along these rays and
predicts density and color at each sampled
position.

Volumetric rendering combines these predictions
to generate the final pixel color.

Camera geometry is therefore a fundamental
part of the original NeRF pipeline.

## 19. Coordinate Convention Warning

Camera coordinate conventions can differ
between software libraries and datasets.

Always verify:
- Axis directions
- Coordinate handedness
- Camera-to-world versus world-to-camera
- Image pixel coordinate directions


