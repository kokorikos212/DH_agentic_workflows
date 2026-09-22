"""Talos Discourse Studio backend package (loaded as ``talos_src``).

The directory also holds the React SPA sources; this file only marks the
Python package boundary. app.py loads this package under the ``talos_src``
alias because the name ``src`` on ``sys.path`` belongs to the
Digital_Humanities engine (see app.py's bootstrap comments).
"""
