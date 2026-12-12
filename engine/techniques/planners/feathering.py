"""Sweep along value transitions with a light release."""
import cv2


def plan(s, seeds):
    gradient = cv2.magnitude(cv2.Sobel(s.gray,-1,1,0), cv2.Sobel(s.gray,-1,0,1))
    return s.trace(seeds, s.error*gradient, 4, .72, (.7,.88,.18), 10)
