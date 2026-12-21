# Ergo Jr photo sweep, for a Jupyter cell: paste all of this into one cell and run it.
#
# Setup: the robot stands on a free bearing and grips an upright post that is fixed to the
# table. The gripped arm cannot turn, so turning m1 turns the base (and its camera).
#
# 1. The gripper opens. The arm goes to the start pose: the lower part straight up, the gripper
#    parallel to the ground (about 15.5 cm up) with jaws that close from the sides of the post.
#    That is the pose with m2..m5 at 0. m1 goes to neutral (camera towards the post).
#    If anything has to move, the cell first asks you to take the post away.
# 2. The cell waits while you put the post between the jaws and fix it to the table.
# 3. The gripper closes on the post.
# 4. m1 turns in 15 degree steps up to 150 degrees, with a photo at every stop: 0, 15, ..., 150.
# 5. m1 goes back to neutral, the gripper opens, and the photos are shown under the cell with
#    a link to download them all as one zip (with angles.csv: the real m1 angle of each photo).
# 6. The photos are stitched here on the Pi into slike/panorama.jpg, which is also in the zip.
#
# The photos are always saved in the folder "slike" as slika_000.jpg, slika_015.jpg, ... (the
# number is the planned angle), and zipped as slike.zip. Each run REPLACES the previous photos.
#
# Before running: stop the robot API in the Poppy web interface, and shut down the other
# notebooks' kernels (Jupyter home page > Running). To stop: Interrupt the kernel (the square
# button); the robot then holds its pose.

import csv
import glob
import math
import os
import re
import shutil
import time

import cv2
import numpy as np
from IPython.display import FileLink, Image, display
from poppy_ergo_jr import PoppyErgoJr

# ---- Settings -------------------------------------------------------------------------
PITCH = 0.0          # m5: tilts the gripper. 0 = parallel to the ground, + tilts down, - tilts up
ARM_POSE = {'m2': 0., 'm3': 0., 'm4': 0., 'm5': PITCH}   # lower arm straight up, gripper level
GRIPPER_OPEN = 0.0      # m6 angle with the jaws open
GRIPPER_CLOSED = -30.0  # m6 angle to close to. More negative = tighter
GRIP_TORQUE = 60     # m6 torque limit, %
GRIP_STALL_DEG = 6   # m6 this far behind its goal = pressing hard enough, stop closing
ARM_TIME = 5.0       # seconds to reach the start pose
ARM_TOL_DEG = 8      # closer than this to ARM_POSE counts as being there
NEUTRAL_M1 = 0.0     # m1 angle where the camera points at the post. None = use where m1 is now.
LEFT = +1            # turn direction of m1: +1 or -1. If it turns the wrong way, change the sign.
STEP_DEG = 15        # a photo every this many degrees
END_DEG = 150        # how far to turn from neutral
MOVE_TIME = 2.0      # seconds for each step
SETTLE_S = 1.0       # wait after each step so the base stops swinging before the photo
M1_TORQUE = 80       # m1 torque limit, % (it turns the whole base)
HOLD_TORQUE = 80     # torque limit for m2..m5 while they hold the arm, %
MAX_ERROR_DEG = 10   # print a note if m1 ends a step further than this from its goal
M1_LIMIT = 150       # XL-320 range is +/-150
FOLDER = 'slike'     # where the photos go; the old ones in it are deleted at the first photo
CAMERA_INDEX = 0     # /dev/video0
PHOTO_TRIES = 4      # attempts per photo; the camera is reopened between attempts
RETURN_TO_NEUTRAL = True
SHOW_PHOTOS = True
PANORAMA = True      # stitch the photos into slike/panorama.jpg at the end
HFOV = 62.2          # camera horizontal field of view, degrees (Raspberry Pi Camera v2)
MIN_VOTES = 6        # matching details that must agree before two photos are joined by them
FEATHER = 22         # half width of the blend at a seam, pixels
# ----------------------------------------------------------------------------------------

HOLD = sorted(ARM_POSE)


class Camera(object):
    def __init__(self, index):
        self.index = index
        self.cap = cv2.VideoCapture(index)

    def ok(self):
        return self.cap.isOpened()

    def reopen(self):
        self.cap.release()
        time.sleep(.5)
        self.cap = cv2.VideoCapture(self.index)

    def photo(self, path):
        """Save a photo; True if it worked. Retries and reopens the camera on failure."""
        for attempt in range(PHOTO_TRIES):
            if attempt:
                print('    no image, reopening the camera (attempt %d/%d)' % (attempt + 1, PHOTO_TRIES))
                self.reopen()
            for _ in range(5):   # drop frames buffered while the base was moving
                self.cap.grab()
            got, img = self.cap.read()
            if got and img is not None:
                cv2.imwrite(path, img)
                return True
        return False

    def close(self):
        self.cap.release()


def move(robot, pose, duration):
    """Move joints to pose, then wait until they arrive or really stop moving."""
    for name, goal in pose.items():
        getattr(robot, name).goto_position(goal, duration, wait=False)
    time.sleep(duration + .3)

    def errors():
        return dict((n, abs(getattr(robot, n).present_position - g)) for n, g in pose.items())

    # goto_position leaves a low speed limit in the motor, so it can lag: give the late ones a
    # normal speed and wait while they still make progress.
    best, still = errors(), 0
    for name, error in best.items():
        if error > 2:
            getattr(robot, name).moving_speed = 25
            getattr(robot, name).goal_position = pose[name]
    while max(best.values()) > 2 and still < 8:   # 8 x 0.25 s without progress = stopped
        time.sleep(.25)
        now = errors()
        still = 0 if any(now[n] < best[n] - .5 for n in now) else still + 1
        best = dict((n, min(now[n], best[n])) for n in now)


def move_m1(robot, goal, duration):
    move(robot, {'m1': goal}, duration)
    error = robot.m1.present_position - goal
    if abs(error) > MAX_ERROR_DEG:
        print('    note: m1 stopped %.1f deg short of %.1f, continuing' % (abs(error), goal))
        robot.m1.goal_position = robot.m1.present_position   # do not keep straining while stopped


def arm_off_pose(robot):
    """The joints that are not at ARM_POSE, as text; empty if the arm is there."""
    return '  '.join('%s=%.1f (goal %.0f)' % (n, getattr(robot, n).present_position, ARM_POSE[n])
                     for n in HOLD
                     if abs(getattr(robot, n).present_position - ARM_POSE[n]) > ARM_TOL_DEG)


def move_arm_to_pose(robot):
    """Move m2..m5 to ARM_POSE."""
    before = dict((n, getattr(robot, n).present_position) for n in HOLD)
    move(robot, ARM_POSE, ARM_TIME)
    for n in HOLD:
        m = getattr(robot, n)
        print('  %s: %6.1f -> %6.1f (goal %.0f)  load %s  %s C'
              % (n, before[n], m.present_position, ARM_POSE[n], m.present_load, m.present_temperature))
    off = arm_off_pose(robot)
    if off:
        print('    note: the arm is not fully in the start pose, continuing: ' + off)
    else:
        print('Start pose reached.')


def open_gripper(robot):
    robot.m6.goto_position(GRIPPER_OPEN, 1.5, wait=False)
    time.sleep(2.)


def close_gripper(robot):
    """Close m6 slowly to GRIPPER_CLOSED, or until the jaws press firmly on something."""
    m6 = robot.m6
    direction = 1 if GRIPPER_CLOSED > GRIPPER_OPEN else -1
    goal, blocked = m6.present_position, 0
    m6.moving_speed = 60   # remove the low speed limit left by goto_position
    while (GRIPPER_CLOSED - goal) * direction > 0:
        goal += direction * .6          # 12 degrees per second
        m6.goal_position = goal
        time.sleep(.05)
        behind = (goal - m6.present_position) * direction
        blocked = blocked + 1 if behind > GRIP_STALL_DEG else 0
        if blocked >= 8:                # still blocked after 0.4 s: not just a late reading
            m6.goal_position = m6.present_position + direction * 2 * GRIP_STALL_DEG   # keep squeezing
            break
    time.sleep(.5)


def load_photos(folder):
    """[(name, image, angle)] in turn order."""
    real = {}
    path = os.path.join(folder, 'angles.csv')
    if os.path.exists(path):
        with open(path) as f:
            real = {r['photo']: float(r['real_deg']) for r in csv.DictReader(f)}
    photos = []
    for name in os.listdir(folder):
        m = re.match(r'(?:slika|photo)_(\d+)(?:_deg)?\.jpe?g$', name, re.I)
        if m:
            image = cv2.imdecode(np.fromfile(os.path.join(folder, name), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                print('  %s cannot be read, skipped' % name)
                continue
            photos.append((int(m.group(1)), name, image, real.get(name, float(m.group(1)))))
    return [p[1:] for p in sorted(photos, key=lambda p: p[0])]


def on_cylinder(points, f, w, h):
    x, y = points[:, 0] - w / 2., points[:, 1] - h / 2.
    return np.stack([f * np.arctan(x / f), f * y / np.hypot(x, f)], 1)


def measure_shift(a, b, f, w, h):
    """Shift (dx, dy) from photo a to b that most matching details agree on, and the votes."""
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(kb) < 2:
        return 0, 0, 0
    norm = cv2.NORM_HAMMING if da.dtype == np.uint8 else cv2.NORM_L2   # ORB or SIFT
    pairs = [m for m in cv2.BFMatcher(norm).knnMatch(da, db, k=2) if len(m) == 2]
    good = [m for m, n in pairs if m.distance < .75 * n.distance]
    if not good:
        return 0, 0, 0
    pa = on_cylinder(np.float32([ka[m.queryIdx].pt for m in good]), f, w, h)
    pb = on_cylinder(np.float32([kb[m.trainIdx].pt for m in good]), f, w, h)
    d = pa - pb
    deg = np.degrees(d[:, 0] / f)
    d = d[(deg > -3) & (deg < 55) & (np.abs(d[:, 1]) < 40)]   # the base only turns one way
    if not len(d):
        return 0, 0, 0
    agree = (np.abs(d[:, None] - d[None]) < (8, 6)).all(2)
    best = agree[agree.sum(1).argmax()]
    dx, dy = np.median(d[best], 0)
    return dx, dy, int(best.sum())


def detail_finder():
    """SIFT if this OpenCV has it (4.4 or newer, or some contrib builds), else ORB."""
    for make in (lambda: cv2.SIFT_create(4000), lambda: cv2.xfeatures2d.SIFT_create(4000)):
        try:
            return make()
        except (AttributeError, cv2.error):
            pass
    print('  (this OpenCV has no SIFT, using ORB: the matching is less reliable)')
    return cv2.ORB_create(4000)


def panorama(photos):
    h, w = photos[0][1].shape[:2]
    f = w / 2. / math.tan(math.radians(HFOV / 2))
    finder = detail_finder()
    feats = [finder.detectAndCompute(cv2.cvtColor(p[1], cv2.COLOR_BGR2GRAY), None) for p in photos]

    xs, ys = [0.], [0.]
    for i in range(len(photos) - 1):
        dx, dy, votes = measure_shift(feats[i], feats[i + 1], f, w, h)
        note = '%d matching details' % votes
        if votes < MIN_VOTES:
            dx, dy = math.radians(abs(photos[i + 1][2] - photos[i][2])) * f, 0
            note = 'WARNING: too little in common, using the recorded angle. This seam may be wrong'
        print('  %s -> %s: %5.1f deg  (%s)' % (photos[i][0], photos[i + 1][0],
                                               math.degrees(dx / f), note))
        xs.append(xs[-1] + dx)
        ys.append(ys[-1] + dy)

    # Bend every photo onto the cylinder
    cyl = int(2 * f * math.atan(w / 2. / f)) - 2
    gx, gy = np.meshgrid((np.arange(cyl) - cyl / 2.) / f, np.arange(h) - h / 2.)
    mx = np.float32(np.tan(gx) * f + w / 2.)
    warped, valid = [], []
    for (_, image, _), dy in zip(photos, ys):
        my = np.float32(gy / np.cos(gx) + h / 2. - dy)
        my += np.float32(dy * (1 - 1 / np.cos(gx)))          # shift on the cylinder, not in the photo
        warped.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR).astype(np.float32))
        valid.append((my >= 0) & (my <= h - 1))
    left = min(xs)
    order = np.argsort(xs, kind='stable')
    centres = [xs[k] - left + cyl / 2. for k in order]
    seams = [(a + b) / 2 for a, b in zip(centres, centres[1:])]

    # Match the brightness of neighbours at the seam, without drifting along the panorama
    logs = [0.]
    for i, seam in enumerate(seams):
        med = []
        for j in (i, i + 1):
            x = int(np.clip(seam - centres[j] + cyl / 2., 25, cyl - 25))
            strip, ok = warped[order[j]][:, x - 25:x + 25], valid[order[j]][:, x - 25:x + 25]
            med.append(np.median(strip[ok]) if ok.any() else 1.)
        logs.append(logs[-1] + float(np.clip(math.log((med[0] + 3) / (med[1] + 3)), -.35, .35)))
    if len(logs) > 2:
        t = np.arange(len(logs))
        logs = np.array(logs) - np.polyval(np.polyfit(t, logs, 1), t)
    gains = np.exp(np.array(logs) - np.mean(logs))

    width = int(max(centres) + cyl / 2.) + 1
    total, weight = np.zeros((h, width, 3)), np.zeros((h, width))
    for i, k in enumerate(order):
        x0 = int(centres[i] - cyl / 2.)
        col, g = np.arange(x0, x0 + cyl), np.ones(cyl)
        if i:
            g *= np.clip((col - seams[i - 1]) / (2. * FEATHER) + .5, 1e-4, 1)
        if i < len(seams):
            g *= np.clip((seams[i] - col) / (2. * FEATHER) + .5, 1e-4, 1)
        m = valid[k] * g[None]
        total[:, x0:x0 + cyl] += warped[k] * gains[i] * m[..., None]
        weight[:, x0:x0 + cyl] += m
    out = np.uint8(np.clip(total / np.maximum(weight, 1e-9)[..., None], 0, 255))
    rows = np.where((weight > 0).mean(1) > .985)[0]          # cut the black edges
    return out[rows[0]:rows[-1] + 1, 6:-6] if len(rows) else out


def make_panorama(folder):
    """Stitch the photos in folder into folder/panorama.jpg. Returns its path, or None."""
    photos = load_photos(folder)
    if len(photos) < 2:
        print('Not enough photos for a panorama.')
        return None
    print('\nMaking the panorama from %d photos, this can take a minute or two...' % len(photos))
    path = os.path.join(folder, 'panorama.jpg')
    result = panorama(photos)
    cv2.imwrite(path, result, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print('Saved %s (%dx%d)' % (path, result.shape[1], result.shape[0]))
    return path


def run_sweep():
    print('Photo sweep, version 11 (version 9 + panorama on the Pi)')
    camera = Camera(CAMERA_INDEX)
    if not camera.ok():
        camera.close()
        print('Cannot open camera %d. Shut down the other notebooks\' kernels and stop the robot '
              'API, then run again.' % CAMERA_INDEX)
        return None
    try:
        robot = PoppyErgoJr(camera='dummy')   # this cell uses the camera itself
    except Exception as e:
        camera.close()
        print('Could not connect to the motors: %s\nShut down the other notebooks\' kernels and '
              'stop the robot API, then run again.' % e)
        return None

    folder = FOLDER
    photos, missing = [], []
    rows = ['photo,planned_deg,real_deg']
    neutral = None
    finished = False
    try:
        # Hold every joint where it is: set the goal to the present position before stiffening.
        torque = {'m1': M1_TORQUE, 'm6': GRIP_TORQUE}
        for name in HOLD + ['m1', 'm6']:
            m = getattr(robot, name)
            m.goal_position = m.present_position
            m.torque_limit = torque.get(name, HOLD_TORQUE)
            m.compliant = False
            m.goal_position = m.present_position
        print('Holding the arm at: ' + '  '.join('%s=%.1f' % (n, getattr(robot, n).present_position)
                                                 for n in HOLD))

        neutral = robot.m1.present_position if NEUTRAL_M1 is None else float(NEUTRAL_M1)
        last = neutral + LEFT * END_DEG
        if abs(neutral) > M1_LIMIT or abs(last) > M1_LIMIT:
            raise RuntimeError('the sweep would take m1 from %.0f to %.0f, beyond +/-%d deg. '
                               'Lower END_DEG, or flip LEFT' % (neutral, last, M1_LIMIT))

        open_gripper(robot)
        off = arm_off_pose(robot)
        distance = abs(robot.m1.present_position - neutral)
        if off or distance > ARM_TOL_DEG:
            input('The robot will move to the start pose. Take the post away and keep the space '
                  'around the arm clear. Press Enter to move, or interrupt the kernel to cancel. ')
        if off:
            move_arm_to_pose(robot)
        print('m1 to neutral (%.1f deg), now at %.1f...' % (neutral, robot.m1.present_position))
        move_m1(robot, neutral, max(2., distance / 15.))

        input('Put the post upright between the open jaws and fix it firmly to the table. Keep '
              'your fingers out of the jaws. Press Enter to close the gripper. ')
        close_gripper(robot)
        print('Gripper closed, m6 at %.1f deg.' % robot.m6.present_position)

        # Only now remove the previous run's files, so a failed start does not lose them.
        os.makedirs(folder, exist_ok=True)
        for old in glob.glob(os.path.join(folder, 'slika_*.jpg')) + [
                os.path.join(folder, 'angles.csv'),
                os.path.join(folder, 'panorama.jpg'), folder + '.zip']:
            if os.path.exists(old):
                os.remove(old)

        for angle in range(0, int(END_DEG) + 1, STEP_DEG):
            goal = neutral + LEFT * angle
            if angle:
                move_m1(robot, goal, MOVE_TIME)
            time.sleep(SETTLE_S)
            path = os.path.join(folder, 'slika_%03d.jpg' % angle)
            if camera.photo(path):
                photos.append(path)
                rows.append('%s,%d,%.1f' % (os.path.basename(path), angle,
                                            LEFT * (robot.m1.present_position - neutral)))
                result = path
            else:
                missing.append(angle)
                result = 'NO PHOTO (camera gave no image)'
            print('  %3d deg: m1 at %6.1f (goal %6.1f)  ->  %s'
                  % (angle, robot.m1.present_position, goal, result))
        finished = True
    except KeyboardInterrupt:
        print('\nStopped by you: holding the current pose.')
    except RuntimeError as e:
        print('\nStopped: %s. Holding the current pose.' % e)
    finally:
        try:
            if finished and RETURN_TO_NEUTRAL:
                print('m1 back to neutral...')
                move_m1(robot, neutral, max(2., END_DEG / 30.))
                open_gripper(robot)
        except (RuntimeError, KeyboardInterrupt) as e:
            print('Could not return to neutral: %s' % e)
        for name in HOLD + ['m1']:
            m = getattr(robot, name)
            m.goal_position = m.present_position
        time.sleep(.2)
        robot.close()
        camera.close()

    print('\n%d photos in %s' % (len(photos), folder)
          + ('; missing at %s deg' % ', '.join(str(a) for a in missing) if missing else ''))
    if missing:
        print('If photos go missing while the motors move, the Pi may be short of power: use the '
              'robot\'s own power supply, not only USB.')
    if SHOW_PHOTOS:
        for path in photos:
            print(path)
            display(Image(filename=path, width=320))
    if photos:
        with open(os.path.join(folder, 'angles.csv'), 'w') as f:
            f.write('\n'.join(rows) + '\n')
        if PANORAMA:
            try:
                path = make_panorama(folder)
                if path:
                    display(Image(filename=path, width=1000))
            except Exception as e:   # the photos and the zip matter more than the panorama
                print('The panorama failed: %s: %s. The photos are fine.' % (type(e).__name__, e))
        print('\nDownload all photos as one zip (click the link):')
        display(FileLink(shutil.make_archive(folder, 'zip', '.', folder).replace(os.getcwd() + os.sep, '')))
    return folder


sweep_folder = run_sweep()
