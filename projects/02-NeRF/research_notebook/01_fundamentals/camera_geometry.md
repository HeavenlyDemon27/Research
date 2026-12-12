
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

