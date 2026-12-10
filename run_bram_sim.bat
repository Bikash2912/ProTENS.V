@echo off
cd /d "C:\Users\bikas\Downloads\temp\ProTENS-V_V3.0"

set "PATH=D:\Vivado\2024.1\bin;D:\Vivado\2024.1\lib\win64.o;D:\Vivado\2024.1\tps\mingw\6.2.0\win64.o\nt\bin;%PATH%"
set "XILINX_VIVADO=D:\Vivado\2024.1"

echo =====================================================================
echo  ProTENS-V V2.0: Compiling shared_activation_ram testbench with xvlog
echo =====================================================================
call xvlog -i rtl\hdl_v2\hdl rtl\hdl_v2\hdl\shared_activation_ram.v rtl\hdl_v2\tb\tb_bram_activation_test.v
if %ERRORLEVEL% neq 0 (
    echo [ERROR] xvlog failed!
    exit /b %ERRORLEVEL%
)

echo =====================================================================
echo  Elaborating testbench with xelab
echo =====================================================================
call xelab -top tb_bram_activation_test -snapshot tb_bram_snapshot -debug typical
if %ERRORLEVEL% neq 0 (
    echo [ERROR] xelab failed!
    exit /b %ERRORLEVEL%
)

echo =====================================================================
echo  Executing simulation with xsim
echo =====================================================================
call xsim tb_bram_snapshot -R
