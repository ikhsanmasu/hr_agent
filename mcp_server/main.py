# MCP Server untuk tool HR (cek sisa cuti)
# Data karyawan masih dummy, di real case tinggal ganti query ke database HRIS.
import logging
import sys

from fastmcp import FastMCP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("mcp_server")

mcp = FastMCP("HR Tools")

# data dummy karyawan
LEAVE_DATA = {
    "EMP001": {"name": "Budi Santoso", "leave_balance": 7},
    "EMP002": {"name": "Siti Rahma", "leave_balance": 12},
    "EMP003": {"name": "Andi Wijaya", "leave_balance": 0},
}


@mcp.tool
def check_leave_balance(employee_id: str) -> dict:
    """Cek sisa cuti karyawan berdasarkan employee_id (contoh: EMP001)."""
    log.info(f"check_leave_balance dipanggil untuk employee_id={employee_id}")
    data = LEAVE_DATA.get(employee_id.strip().upper())
    if not data:
        log.warning(f"employee_id {employee_id} tidak ditemukan")
        return {"error": f"Karyawan dengan id {employee_id} tidak ditemukan"}
    return {
        "employee_id": employee_id.strip().upper(),
        "name": data["name"],
        "leave_balance": data["leave_balance"],
        "unit": "hari",
    }


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=8001)
