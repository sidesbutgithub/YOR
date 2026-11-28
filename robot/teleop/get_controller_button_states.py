#helper script for getting desired button ids for new controller
import pygame
from pygame.joystick import Joystick
pygame.init()
if pygame.joystick.get_count() < 1:
    raise RuntimeError("No joystick detected")
joystick = Joystick(0)
while True:
    print([joystick.get_button(i) for i in range(joystick.get_numbuttons())])