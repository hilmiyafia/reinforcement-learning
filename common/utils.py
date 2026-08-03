import cv2
import numpy
import pymunk

TWO_PI = 2 * numpy.pi
DEG_2_RAD = numpy.pi / 180
RAD_2_DEG = 180 / numpy.pi
WHITE = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

def normalize(angle):
    return numpy.arctan2(numpy.sin(angle), numpy.cos(angle))

def encode(angle):
    return numpy.sin(angle), numpy.cos(angle)

class ControlledJoint(pymunk.SimpleMotor):

    def __init__(self, joint, body_a, body_b, p_gain=10.0, angle_range=(None, None)):
        super().__init__(body_a, body_b, 0)
        self.joint = joint
        self.p_gain = p_gain
        self.target_angle = self.a.angle - self.b.angle
        self.max_rate = 20.0
        self.min_angle = None if angle_range[0] is None else angle_range[0] * DEG_2_RAD
        self.max_angle = None if angle_range[1] is None else angle_range[1] * DEG_2_RAD

    def update_joint(self, action=0.0):
        self.target_angle += action
        self.target_angle = numpy.clip(self.target_angle, self.min_angle, self.max_angle)
        error = normalize(self.target_angle - (self.a.angle-self.b.angle))
        self.rate = numpy.clip(error * self.p_gain, -self.max_rate, self.max_rate)

def create_controlled_join(space, body_a, body_b, position, angle_range):
    joint = pymunk.PivotJoint(body_a, body_b, position)
    control = ControlledJoint(joint, body_a, body_b, angle_range=angle_range)
    space.add(joint, control)
    return control

def create_segment(space, point_1, point_2, radius, mass, group=None, friction=0.8, elasticity=0.0):
    x1, y1 = point_1
    x2, y2 = point_2
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    a = x1 - x, y1 - y
    b = x2 - x, y2 - y
    body = pymunk.Body(mass, pymunk.moment_for_segment(mass, a, b, radius))
    body.position = x, y
    segment = pymunk.Segment(body, a, b, radius)
    segment.friction = friction
    segment.elasticity = elasticity
    if group is not None:
        segment.filter = pymunk.ShapeFilter(group=group)
    space.add(segment.body, segment)
    return segment

def create_circle(space, center, radius, mass, group=None, friction=0.8, elasticity=0.0):
    body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, radius))
    body.position = center
    circle = pymunk.Circle(body, radius)
    circle.friction = friction
    circle.elasticity = elasticity
    if group is not None:
        circle.filter = pymunk.ShapeFilter(group=group)
    space.add(circle.body, circle)
    return circle

def create_poly(space, body, vertices, group=None):
    shape = pymunk.Poly(body, vertices)
    shape.friction = 1
    shape.elasticity = 0
    if group is not None:
        shape.filter = pymunk.ShapeFilter(group=group)
    space.add(shape)
    return shape

def render_segment(frame, segment, color=(255, 0, 0), offset=(0, 0)):
    ox, oy = offset
    vertices = []
    for vertex in [segment.a, segment.b]:
        x, y = vertex.rotated(segment.body.angle) + segment.body.position
        vertices.append([int(x + ox), int(y + oy)])
    cv2.line(frame, vertices[0], vertices[1], color, int(segment.radius))
    return frame

def render_circle(frame, circle, color=(255, 0, 0), offset=(0, 0)):
    ox, oy = offset
    x, y = circle.body.position
    cv2.circle(frame, (int(x + ox), int(y + oy)), int(circle.radius), color, -1)
    return frame

def render_poly(frame, poly, color=(0, 255, 0), offset=(0, 0)):
    ox, oy = offset
    vertices = []
    for vertex in poly.get_vertices():
        x, y = vertex + poly.body.position
        vertices.append([int(x + ox), int(y + oy)])
    cv2.fillPoly(frame, [numpy.int32(vertices)], color)
    return frame
