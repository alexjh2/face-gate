from scipy.spatial import distance

class SimpleTracker:
    def __init__(self, max_dist=50, max_lost=15):
        self.next_id = 1
        self.tracks = {}  # id -> dict with bbox, centroid, lost count
        self.max_dist = max_dist
        self.max_lost = max_lost

    def update(self, detections):
        updated_tracks = {}
        centroids = [[(l + r) // 2, (t + b) // 2] for (t, r, b, l) in detections]

        for track_id, track in self.tracks.items():
            # try to match with new detections
            best_dist = self.max_dist + 1
            best_det = None
            for i, c in enumerate(centroids):
                d = distance.euclidean(track["centroid"], c)
                if d < best_dist:
                    best_dist = d
                    best_det = i
            if best_det is not None:
                # update existing track
                updated_tracks[track_id] = {
                    "bbox": detections[best_det],
                    "centroid": centroids[best_det],
                    "lost": 0
                }
                detections.pop(best_det)
                centroids.pop(best_det)
            else:
                # no match; increment lost
                track["lost"] += 1
                if track["lost"] < self.max_lost:
                    updated_tracks[track_id] = track

        # add new tracks for unmatched detections
        for det, c in zip(detections, centroids):
            updated_tracks[self.next_id] = {
                "bbox": det,
                "centroid": c,
                "lost": 0
            }
            self.next_id += 1

        self.tracks = updated_tracks
        return self.tracks
