"""Rectified pinhole image of vertical, one-sided ArUco prints in the world."""
import math
import cv2
import numpy as np


def camera_jpeg(gray):
    # The physical OAK topic carries color JPEGs, including for a monochrome print.
    return cv2.imencode('.jpg', cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))[1].tobytes()


class MarkerCamera:
    def __init__(self, world, markers, width, height, k, *, mount=(.08, 0., .24)):
        self.world = world
        self.mount = mount
        self.markers = markers
        self.width, self.height = width, height
        self.fx, self.cx, self.fy, self.cy = k[0], k[2], k[4], k[5]
        self.column = (np.arange(width)-self.cx)/self.fx
        self.row = (np.arange(height)-self.cy)/self.fy
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        draw = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        self.textures = {m['id']: np.pad(draw(dictionary,m['id'],70),10,constant_values=255) for m in markers}

    def visible_columns(self, origin, rays, depth):
        # Stop just ahead of the paper to tolerate quantization of the support cell.
        lengths = np.linalg.norm(rays,axis=1)
        distance = np.maximum(0., depth*lengths-self.world.resolution)
        steps = np.arange(0., distance.max()+self.world.resolution/2, self.world.resolution/2)
        xy = origin + (rays/lengths[:,None])[:, None, :]*steps[None,:,None]
        col, row = self.world.pixel_xy(xy[:,:,0], xy[:,:,1])
        col, row = np.floor(col).astype(int), np.floor(row).astype(int)
        h,w = self.world.cells.shape
        free = ((col>=0)&(row>=0)&(col<w)&(row<h)&
                (self.world.cells[row.clip(0,h-1), col.clip(0,w-1)]==0))
        return np.all(free | (steps[None,:]>=distance[:,None]), axis=1)

    def image(self, pose=None):
        x,y,yaw = self.world.world_pose() if pose is None else pose
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([forward[1], -forward[0]])
        origin = np.array([x,y])+self.mount[0]*forward-self.mount[1]*right
        rays = forward + self.column[:,None]*right
        image = np.full((self.height,self.width), 160, np.uint8)
        zbuffer = None
        for tag in self.markers:
            center = np.array([tag['x'],tag['y']])
            normal = np.array([math.cos(tag['normal_rad']),math.sin(tag['normal_rad'])])
            relative = center-origin
            if relative@normal >= 0 or relative@forward < -.2 or np.linalg.norm(relative)>12.:
                continue
            denom = rays@normal
            depth = np.divide(relative@normal, denom, out=np.full(self.width,np.inf), where=denom < -1e-8)
            cols = np.flatnonzero((depth>.03) & (depth<12.))
            if not len(cols):
                continue
            # The bitmap includes one white cell around the seven-cell black square.
            size = tag['size']*9/7
            paper_right = np.array([-normal[1],normal[0]])
            u = ((rays[cols]*depth[cols,None]-relative)@paper_right)/size+.5
            on_paper = (u>=0)&(u<1.)
            cols, u = cols[on_paper], u[on_paper]
            if not len(cols):
                continue
            visible = self.visible_columns(origin,rays[cols],depth[cols])
            cols,u = cols[visible],u[visible]
            if not len(cols):
                continue
            if zbuffer is None:
                zbuffer = np.full(image.shape, np.inf)
            v = (tag['height']-self.mount[2]+self.row[:,None]*depth[cols])/size+.5
            rows, ii = np.nonzero((v>=0)&(v<1.)&(depth[cols]<zbuffer[:,cols]))
            pixels = cols[ii]
            texture = self.textures[tag['id']]
            image[rows,pixels] = texture[(v[rows,ii]*len(texture)).astype(int), (u[ii]*len(texture)).astype(int)]
            zbuffer[rows,pixels] = depth[pixels]
        return image
