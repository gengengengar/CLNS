import uuid
import smbclient
from smbprotocol.connection import Connection, Dialects
from smbprotocol import File, CreateDisposition, CreateOptions, FileAttributes

# Set your NAS credentials
NAS_SERVER = "agmn-nas-1.zoologie.uni-koeln.de"
NAS_SHARE = "Cluster"  # e.g., "home", "data", "research"
USERNAME = "jkaatz"
PASSWORD = "E$*S&RKa~.9t4ui"
PORT = 445
REMOTE_FILE_PATH = "/ComputeCluster/projects/lab-data/Collaboration/ibehave_krabbe/ID631_20230729_OF/hpc_english.pdf"  # relative to the share root

# Set up smbclient authentication
smbclient.ClientConfig(username=USERNAME, password=PASSWORD)

# Set up the connection
try:
    print("Connecting to NAS...")

    # Create a new connection with a UUID and specify the correct dialect
    conn = Connection(uuid.uuid4(), NAS_SERVER, PORT)
    conn.connect(Dialects.SMB_2_1)  # Use SMB 2.1 dialect, adjust to SMB_3_0_2 if needed

    # Access the file share
    share = conn.tree(NAS_SHARE)

    # Open the file from the share
    file = File(share, REMOTE_FILE_PATH)
    file.create(
        CreateDisposition.FILE_OPEN,  # Open the file if it exists
        CreateOptions.FILE_NON_DIRECTORY_FILE,  # Treat it as a file, not a directory
        FileAttributes.FILE_ATTRIBUTE_NORMAL,
    )

    print("File is accessible!")

except Exception as e:
    print(f"❌ Error: {e}")
