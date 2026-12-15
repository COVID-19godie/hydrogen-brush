"""One baseline per session. Keep all raw QA records in the daemon history."""
import hashlib
import math
from dataclasses import dataclass


@dataclass
class ReviewState:
    previous: tuple | None = None

    def reset(self):
        self.previous = None

    def compare(self, scope, image, metrics, path):
        digest = hashlib.blake2b(image.tobytes(), digest_size=16).digest()
        values = {k: v for k, v in metrics.items()
                  if type(v) in (int, float) and math.isfinite(v)}
        alerts = set(metrics.get("warnings", []))
        for group in metrics.get("qa_groups", {}).values():
            alerts.update(group.get("warnings", []))
        baseline = self.previous is None or self.previous[0] != scope
        if baseline:
            result = {"state": "baseline", "metrics": values, "warnings": sorted(alerts)}
        else:
            _, old_digest, old, old_alerts = self.previous
            changes = {k: round(v - old[k], 6) for k, v in values.items()
                       if k in old and v != old[k]}
            changed = digest != old_digest or old != values or alerts != old_alerts
            result = {"state": "changed" if changed else "unchanged"}
            if changed:
                result.update(delta=changes, added=sorted(alerts - old_alerts),
                              cleared=sorted(old_alerts - alerts))
                if old.keys() != values.keys():
                    result["new_metrics"] = {k: values[k] for k in values.keys() - old.keys()}
                    result["removed_metrics"] = sorted(old.keys() - values.keys())
        if result["state"] != "unchanged":
            result["image_path"] = str(path)
        self.previous = scope, digest, values, alerts
        return result
