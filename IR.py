import RPi.GPIO as GPIO
import time

class IRController:
    def __init__(self):
        self.IR_LED_PIN = 13      # IR illumination LED
        self.FLASH_LED_PIN = 19   # Flash LED for pupil constriction
        self.pwm = None
        self.gpio_setup = False

    def setup(self):
        """
        Sets up GPIO using RPi.GPIO and initializes PWM for the flash.
        """
        try:
            # Use BCM pin numbering
            GPIO.setmode(GPIO.BCM)
            
            # Setup IR LED as a simple output
            GPIO.setup(self.IR_LED_PIN, GPIO.OUT)
            GPIO.output(self.IR_LED_PIN, GPIO.LOW)  # Start off
            
            # Setup Flash LED as PWM output
            GPIO.setup(self.FLASH_LED_PIN, GPIO.OUT)
            
            # PWM frequency = 1000 Hz
            self.pwm = GPIO.PWM(self.FLASH_LED_PIN, 1000)
            self.pwm.start(0)  # Start with LED off (0% duty cycle)
            
            self.gpio_setup = True
            print("IR Controller: GPIO setup complete using RPi.GPIO.")
        except Exception as e:
            print(f"Error setting up GPIO: {e}")
            self.cleanup()
            raise

    def turn_on_ir(self):
        """Turns the IR illumination LED on."""
        try:
            GPIO.output(self.IR_LED_PIN, GPIO.HIGH)
            print("IR LED: ON")
        except Exception as e:
            print(f"Error turning on IR: {e}")

    def turn_off_ir(self):
        """Turns the IR illumination LED off."""
        try:
            GPIO.output(self.IR_LED_PIN, GPIO.LOW)
            print("IR LED: OFF")
        except Exception as e:
            print(f"Error turning off IR: {e}")

    def blink_flash(self, duration=0.2, brightness=10):
        """
        Blinks the flash LED with 10% duty cycle for 200ms
        to trigger pupil constriction.
        """
        if self.pwm is None:
            print("Error: PWM not setup. Cannot blink flash.")
            return

        print(f"Blinking flash: {brightness}% duty cycle for {duration*1000:.0f}ms")
        
        try:
            # Set brightness
            self.pwm.ChangeDutyCycle(brightness)
            
            # Wait for duration
            time.sleep(duration)
            
        except Exception as e:
            print(f"Error during flash blink: {e}")
        finally:
            # Always turn LED off
            try:
                self.pwm.ChangeDutyCycle(0)
            except Exception:
                pass

    def cleanup(self):
        """
        Stops PWM and cleans up all GPIO channels.
        """
        try:
            if self.pwm is not None:
                self.pwm.stop()
                self.pwm = None
            
            # This cleans up all channels used by RPi.GPIO
            GPIO.cleanup()
            self.gpio_setup = False
            print("IR Controller: GPIO cleanup complete.")
        except Exception as e:
            print(f"Error during GPIO cleanup: {e}")
