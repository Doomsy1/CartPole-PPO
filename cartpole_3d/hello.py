import pybullet as p
import time
import pybullet_data

physicsClient = p.connect(p.GUI)  # or p.DIRECT for non-graphical version
p.setAdditionalSearchPath(pybullet_data.getDataPath())  # optionally
p.setGravity(0, 0, -10)
planeId = p.loadURDF("plane.urdf")
cubeStartPos = [0, 0, 0]
cubeStartOrientation = p.getQuaternionFromEuler([0, 0, 0])
robotID = p.loadURDF(
    "cartpole_3d.urdf",
    cubeStartPos,
    cubeStartOrientation,
    useFixedBase=1,
    flags=p.URDF_USE_INERTIA_FROM_FILE,
)

# Joint indices: 0 -> prismatic slider, 1 -> pole hinge
slider_joint = 0
pole_joint = 1

# Release the slider so it can move freely
p.setJointMotorControl2(robotID, slider_joint, p.VELOCITY_CONTROL, force=0)

# Release the pole joint as well
p.setJointMotorControl2(robotID, pole_joint, p.VELOCITY_CONTROL, force=0)

# Give the pole a tiny initial tilt so it doesn't balance perfectly upright
p.resetJointState(robotID, pole_joint, targetValue=0.1, targetVelocity=0.0)

for i in range(10000):
    p.stepSimulation()
    time.sleep(1.0 / 240.0)

cubePos, cubeOrn = p.getBasePositionAndOrientation(robotID)
print(cubePos, cubeOrn)
p.disconnect()
