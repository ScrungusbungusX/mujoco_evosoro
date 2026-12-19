from abc import ABC, abstractmethod

class BaseController(ABC):

    @abstractmethod
    def get_actions(self, time, robot):
    # Generate actuation values for the robot
    # Parameters are current simulation time and robot morphology
    # Returns the voxel IDs to actuation values
        pass
