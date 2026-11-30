"""Exercise a complete cycle on real hardware before the operator station is released."""
import os
from pathlib import Path
import sqlite3

from continuous_inspection import ALL, ContinuousProgress


class PhysicalTrial(ContinuousProgress):
    def __init__(self, directory):
        database = Path(directory)/'inspection.sqlite3'
        if database.is_file():
            with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as existing:
                if not existing.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='physical_trial'").fetchone():
                    raise ValueError('实物验收必须使用独立工件库')
        super().__init__(directory)
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS physical_trial (id INTEGER PRIMARY KEY)')

    def configure(self, versions, released):
        # The per-hole loader still verifies every actual blind matrix and frozen artifact.
        super().configure(versions,set(versions)==ALL)

    def summary(self):
        data = super().summary()
        data['workflow']['trial'] = True
        return data


if __name__ == '__main__':
    if os.getenv('SOARM_PORT') != '18786' or os.getenv('SOARM_INSPECTION_STATE') != '/qualification-state':
        raise SystemExit('实物验收仅在独立端口和验收库运行')
    from candidate_live import main
    main(PhysicalTrial)
