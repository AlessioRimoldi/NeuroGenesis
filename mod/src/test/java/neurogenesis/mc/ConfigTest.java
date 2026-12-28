package neurogenesis.mc;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class ConfigTest {
	/** The control protocol has no authentication: only this machine may connect unless asked otherwise. */
	@Test
	void controlPortListensOnLoopbackByDefault() {
		String before = System.getProperty("neurogenesis.bind");
		System.clearProperty("neurogenesis.bind");
		try {
			if (System.getenv("NG_CONTROL_BIND") == null) {
				assertEquals("127.0.0.1", Config.load().bindAddress());
			}
			System.setProperty("neurogenesis.bind", "0.0.0.0");
			assertEquals("0.0.0.0", Config.load().bindAddress());
		} finally {
			if (before == null) {
				System.clearProperty("neurogenesis.bind");
			} else {
				System.setProperty("neurogenesis.bind", before);
			}
		}
	}
}
