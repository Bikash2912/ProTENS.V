@echo off
echo =====================================================================
echo  ProTENS-V V2.0: Launching Vivado Synthesis, Implementation and Bitstream
echo  Target: PYNQ-Z2 (XC7Z020CLG400-1)
echo =====================================================================
call D:\Vivado\2024.1\bin\vivado.bat -mode batch -source scripts\generate_bitstream.tcl -notrace
echo =====================================================================
echo  Finished bitstream generation! Check pynq\ folder for protensv.bit and protensv.hwh.
echo =====================================================================
pause
