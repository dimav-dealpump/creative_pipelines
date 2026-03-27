#!/bin/bash
set -e

echo "Running database migrations..."
python -c "
from src.assets.database import AssetDatabase
from src.config import settings
db = AssetDatabase(settings.database_url)
db.migrate()
db.close()
print('Migrations complete.')
"

exec "$@"
